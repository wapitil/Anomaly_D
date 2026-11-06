"""检索方案 A/B：同一批 patch 上并列跑多种最近邻实现。

跑法（板端仓库根目录）:
    python3 tools/ab_knn.py --video /path/record.mp4 --every 15 --limit 200
    python3 tools/ab_knn.py --images data/normal --stride 2
    python3 tools/ab_knn.py --bank models/cur_feat.npz --variants brute,pca

每帧只提一次特征，同一份 patch 依次喂给各变体，保证比较的只有检索本身。
输出每个变体的平均/p95 检索耗时、相对 baseline 的最大分数偏移、跨阈值
翻转帧数、最近邻 top-1 一致率。

判读方式:
    翻转帧数 = 0 且 top-1 一致率高  → 变体可用，直接换
    翻转帧数为个位数               → 可用，但阈值要重新校准
    翻转帧数明显偏高               → 粗筛候选不够，加大 --candidates 再试
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.infer_test import iter_camera, iter_images, iter_video
from vision.knn import VARIANTS, subsample_patches
from vision.learn import PATCH_COLUMNS, PATCH_ROWS, fuse
from vision.model import (
    DEFAULT_MODEL_PATH,
    BpuFeatureExtractor,
    prep_frame,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger("ab_knn")


def build_variants(names, features, coarse_dim, candidates):
    """按名字实例化检索器；构建耗时单独打印，不计进检索延迟。"""
    built = {}
    for name in names:
        factory = VARIANTS.get(name)
        if factory is None:
            raise SystemExit(f"未知变体: {name}（可选: {', '.join(VARIANTS)}）")
        started = time.perf_counter()
        if name == "brute":
            built[name] = factory(features)
        else:
            built[name] = factory(
                features, coarse_dim=coarse_dim, candidates=candidates
            )
        logger.info(
            "变体已就绪: %-6s 构建 %.2fs", name, time.perf_counter() - started
        )
    return built


def percentiles(values, *points):
    array = np.asarray(values, dtype=np.float32)
    return [float(np.percentile(array, point)) for point in points]


def print_report(names, durations, scores, threshold, indices, extract_ms):
    baseline = names[0]
    base_scores = np.asarray(scores[baseline], dtype=np.float32)
    base_indices = indices[baseline]

    print()
    print(f"bank 阈值: {threshold:.6f}    检测帧数: {len(base_scores)}")
    print(f"提特征耗时（所有变体共用）: 平均 {extract_ms:.0f}ms")
    print()
    header = (
        f"{'变体':<8}{'平均ms':>9}{'p95ms':>9}"
        f"{'最大分数偏移':>14}{'翻转帧':>8}{'top-1一致':>10}"
    )
    print(header)
    print("-" * len(header))

    for name in names:
        mean_ms, p95_ms = percentiles(durations[name], 50, 95)
        current_scores = np.asarray(scores[name], dtype=np.float32)
        delta = np.abs(current_scores - base_scores)
        flips = int(
            np.sum((current_scores > threshold) != (base_scores > threshold))
        )
        same = float(np.mean(indices[name] == base_indices)) * 100.0
        print(
            f"{name:<8}{mean_ms:>9.1f}{p95_ms:>9.1f}"
            f"{float(delta.max()):>14.6f}{flips:>8d}{same:>9.1f}%"
        )
    print()
    print("提示: 翻转帧 > 0 说明阈值需要按该变体重新校准，不能直接沿用。")


def main():
    parser = argparse.ArgumentParser(description="最近邻检索方案 A/B 对比")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video", help="输入视频文件路径")
    group.add_argument("--images", help="输入图片目录")
    group.add_argument("--camera", action="store_true", help="直接用板载摄像头")
    parser.add_argument(
        "--bank",
        default=str(REPO_ROOT / "models" / "cur_feat.npz"),
        help="normal bank 文件",
    )
    parser.add_argument(
        "--model", default=str(DEFAULT_MODEL_PATH), help="BPU 特征模型 .bin"
    )
    parser.add_argument("--every", type=int, default=15, help="视频每 N 帧取一帧")
    parser.add_argument("--seconds", type=float, help="camera 模式最长运行秒数")
    parser.add_argument("--limit", type=int, default=0, help="最多检测多少帧，0 为全部")
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="patch 抽样步长（2 表示 2x2 抽样，query 降到 1/4）",
    )
    parser.add_argument(
        "--variants",
        default="brute,pca",
        help=f"要对比的变体，逗号分隔（可选: {', '.join(VARIANTS)}）",
    )
    parser.add_argument("--coarse-dim", type=int, default=48, help="PCA 粗筛维度")
    parser.add_argument(
        "--candidates", type=int, default=256, help="粗筛保留的候选数量"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    bank_path = Path(args.bank)
    if not bank_path.is_file():
        raise SystemExit(f"没有找到 bank: {bank_path}")
    with np.load(bank_path) as saved:
        features = saved["normal_features"].astype(np.float32)
        threshold = float(saved["threshold"])
    logger.info("bank 已加载: memory=%d dim=%d", len(features), features.shape[1])

    names = [name.strip() for name in args.variants.split(",") if name.strip()]
    if not names:
        raise SystemExit("至少需要一个变体")
    if names[0] != "brute":
        names.insert(0, "brute")

    variants = build_variants(names, features, args.coarse_dim, args.candidates)

    if args.video:
        frames = iter_video(args.video, args.every)
    elif args.images:
        frames = iter_images(args.images)
    else:
        frames = iter_camera(args.every, args.seconds)

    durations = {name: [] for name in names}
    scores = {name: [] for name in names}
    indices = {name: [] for name in names}
    extract_total = 0.0
    frame_count = 0

    extractor = BpuFeatureExtractor(model_path=args.model)
    extractor.start()
    try:
        for _, frame in frames:
            if args.limit and frame_count >= args.limit:
                break

            started = time.perf_counter()
            layer2, layer3 = extractor.extract(prep_frame(frame))
            patches = fuse(layer2, layer3)
            if args.stride > 1:
                patches = subsample_patches(
                    patches, args.stride, PATCH_ROWS, PATCH_COLUMNS
                )
            extract_total += time.perf_counter() - started

            for name in names:
                started = time.perf_counter()
                distances, nearest = variants[name].search(patches)
                durations[name].append(time.perf_counter() - started)
                scores[name].append(float(distances.max()))
                indices[name].append(int(nearest[int(np.argmax(distances))]))

            frame_count += 1
            if frame_count % 20 == 0:
                logger.info("已检测 %d 帧", frame_count)
    finally:
        extractor.close()

    if not frame_count:
        raise SystemExit("没有取到任何帧")

    print_report(
        names,
        durations,
        scores,
        threshold,
        {name: np.asarray(indices[name], dtype=np.int32) for name in names},
        extract_total / frame_count * 1000.0,
    )


if __name__ == "__main__":
    main()
