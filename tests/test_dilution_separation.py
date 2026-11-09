"""池化稀释 / 分辨率分离度实验（不依赖 BPU）。

背景：板上 35 张 drop 帧只报出 14 张，漏检帧分数集中在 1.0~1.6，
与正常帧长尾（阈值 1.650 = 正常 max × 1.10）重叠。
怀疑根因是"缺陷信号太弱"：320×180 输入下亮斑只剩 ~11×5px，
只覆盖 1~2 个 patch，再被 fuse() 的 3×3 平均池化稀释 9 倍。

本脚本用 CPU 版 torchvision ResNet18 影子提取器复刻生产链路
（同一套 fuse 数学、同一个 Nearest、同一种留一法阈值），对比四种配置：

  A. 320 + 3×3 池化   （生产现状）
  B. 320 + 无池化
  C. 640 + 3×3 池化
  D. 640 + 无池化

每种配置回答：正常帧分数分布（留一法）和缺陷帧分数差多少、
阈值（正常 max × 1.10）能报出几张缺陷帧、缺陷帧最高分 patch 落在哪。

输入二选一：
  1. 视频文件 —— ffmpeg 顺序抽帧（1fps），自动分类：亮斑帧(缺陷)/
     黑条帧/正常帧；正常帧进影子库，亮斑帧进测试集
  2. 批次目录（data/HB_APP/<批次>/）—— 按 kept.json 划分：
     kept 帧(人工留下的)进影子库，dropped 帧 + 附加缺陷图进测试集；
     同时自动体检：影子库里有几帧含亮斑（建库纯度）、
     测试集里有几帧真含亮斑（有效缺陷样本数）

注意：影子提取器是 float32 的 ImageNet 预训练权重，不是板上量化
resnet18.bin——量的是"分辨率/池化"的几何效应，量化差异要靠板上
验证补充。结论只用于决定"要不要重编译 640 / 要不要改池化"。

用法：
    python3 tests/test_dilution_separation.py <视频或批次目录> [附加缺陷图...]
默认视频 ~/Downloads/front_20261104_091413.mp4，附加图 ~/Downloads/000027.jpg

性能要点：
  - 视频 ffmpeg 顺序抽帧（1fps），不走 OpenCV 逐秒 seek（长 GOP 上极慢）
  - 每个分辨率只提一遍特征，A/B 共用 320、C/D 共用 640
  - 影子库最多 60 帧（超过均匀抽样），控制留一法耗时
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import resnet18, ResNet18_Weights

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision.learn import Nearest  # noqa: E402  复用生产 kNN，保证度量一致

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RANDOM_SEED = 20260727
CORESET_RATIO = 0.10
THRESHOLD_SCALE = 1.10
DEFECT_BLOB_AREA = 150  # 全分辨率下 gray>185 最大连通域达到该面积即判"含亮斑"
DARK_AREA = 40000  # 全分辨率下 gray<60 超过该面积为黑条帧
MAX_BANK_FRAMES = 60  # 影子库帧数上限


# ---------------------------------------------------------------------------
# 影子特征提取器：ResNet18 layer2 (128ch, stride 8) + layer3 (256ch, stride 16)
# ---------------------------------------------------------------------------


class ShadowExtractor:
    def __init__(self):
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        net.eval()
        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3

    @torch.no_grad()
    def extract(self, image_bgr):
        """输入 BGR 任意尺寸，返回 (layer2, layer3) NHWC float32。"""
        x = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(x.transpose(2, 0, 1))[None]
        x = self.stem(x)
        x = self.layer1(x)
        l2 = self.layer2(x)[0].permute(1, 2, 0).numpy()
        l3 = self.layer3(x)[0].permute(1, 2, 0).numpy()
        return l2, l3


def _pool_3x3(x):
    """与 cv2.boxFilter(ksize=3, normalize=True, BORDER_CONSTANT) 数学等价的
    numpy 实现：3×3 求和、出界当 0、恒除 9。不依赖 OpenCV 版本对多通道的
    支持差异（本地 OpenCV 5 对 256 通道 layer3 会直接报错）。"""
    h, w, _ = x.shape
    padded = np.zeros((h + 2, w + 2, x.shape[2]), np.float32)
    padded[1:-1, 1:-1] = x
    out = np.zeros_like(x)
    for dy in range(3):
        for dx in range(3):
            out += padded[dy:dy + h, dx:dx + w]
    return out / 9.0


def _resize_linear(src, dst_w, dst_h):
    """cv2.resize INTER_LINEAR 的 numpy 等价实现（HWC，任意通道数）。
    像素中心映射: src = (dst + 0.5) * scale - 0.5，出界夹紧。"""
    h, w, _ = src.shape
    ys = np.clip((np.arange(dst_h) + 0.5) * (h / dst_h) - 0.5, 0, h - 1)
    xs = np.clip((np.arange(dst_w) + 0.5) * (w / dst_w) - 0.5, 0, w - 1)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[None, :, None]
    wx = (xs - x0)[None, None, :]
    tl = src[y0[:, None], x0[None, :]]
    tr = src[y0[:, None], x1[None, :]]
    bl = src[y1[:, None], x0[None, :]]
    br = src[y1[:, None], x1[None, :]]
    return ((1 - wy) * (1 - wx) * tl + (1 - wy) * wx * tr
            + wy * (1 - wx) * bl + wy * wx * br).astype(np.float32)


def fuse_variant(layer2, layer3, pooling=True):
    """复刻 vision.learn.fuse（输入 HWC），池化可开关；其余数学完全一致。"""
    if pooling:
        layer2 = _pool_3x3(layer2)
        layer3 = _pool_3x3(layer3)
    layer3 = _resize_linear(layer3, layer2.shape[1], layer2.shape[0])
    embedding = np.concatenate((layer2, layer3), axis=2)
    return embedding.reshape(-1, embedding.shape[2]).astype(np.float32, copy=True)


# ---------------------------------------------------------------------------
# 帧分类与输入装载
# ---------------------------------------------------------------------------


def classify_frame(image):
    """返回 (类别, 亮斑面积, 亮斑中心)；类别: normal/defect/dark_band。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    nlbl, lab = cv2.connectedComponents((gray > 185).astype(np.uint8))
    best, center = 0, None
    for i in range(1, nlbl):
        area = int((lab == i).sum())
        if area > best:
            ys, xs = np.where(lab == i)
            best = area
            center = (int(xs.mean()), int(ys.mean()))
    kind = "normal"
    if int((gray < 60).sum()) > DARK_AREA:
        kind = "dark_band"
    elif best >= DEFECT_BLOB_AREA:
        kind = "defect"
    return kind, best, center


def load_video(video_path, extra_paths, log):
    """ffmpeg 顺序抽帧（1fps），自动分类。返回 (影子库帧, 测试帧)。"""
    log("ffmpeg 顺序抽帧中（1fps）…")
    with tempfile.TemporaryDirectory(prefix="dilution_") as tmp:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(video_path),
             "-vf", "fps=1", "-q:v", "2", f"{tmp}/f_%04d.jpg"],
            check=True,
        )
        frames = [(f.name, cv2.imread(f)) for f in sorted(Path(tmp).glob("f_*.jpg"))]
    if not frames:
        raise RuntimeError(f"视频抽帧失败: {video_path}")

    bank, test = [], []
    for name, img in frames:
        kind, blob, center = classify_frame(img)
        seconds = int(name[2:6])
        if kind == "normal":
            bank.append((f"t={seconds}s", img, kind))
        elif kind == "defect":
            test.append((f"t={seconds}s", img, f"亮斑{blob}px@{center}"))
    for path in extra_paths:
        img = cv2.imread(str(path))
        if img is None:
            log(f"  附加缺陷图读不到，跳过: {path}")
            continue
        kind, blob, center = classify_frame(img)
        test.append((path.name, img, f"附加图 亮斑{blob}px@{center}"))
    return bank, test


def load_batch(batch_dir, extra_paths, log):
    """批次目录：kept 帧进影子库，dropped 帧 + 附加图进测试集。"""
    original = Path(batch_dir) / "original"
    if not original.is_dir():
        raise RuntimeError(f"目录里没有 original/: {batch_dir}")
    kept_file = Path(batch_dir) / "kept.json"
    dropped = set()
    if kept_file.is_file():
        dropped = set(json.loads(kept_file.read_text()).get("dropped", []))
        log(f"kept.json: {len(dropped)} 帧被人工剔除")

    bank, test = [], []
    bank_spots, test_spots = 0, 0
    for path in sorted(original.glob("*.jpg")):
        img = cv2.imread(str(path))
        if img is None:
            continue
        kind, blob, center = classify_frame(img)
        spot = f" 亮斑{blob}px@{center}" if kind == "defect" else ""
        if path.name in dropped:
            test.append((path.name, img, f"人工剔除{spot}"))
            test_spots += kind == "defect"
        else:
            bank.append((path.name, img, kind))
            bank_spots += kind == "defect"
    for path in extra_paths:
        img = cv2.imread(str(path))
        if img is None:
            log(f"  附加缺陷图读不到，跳过: {path}")
            continue
        kind, blob, center = classify_frame(img)
        test.append((path.name, img, f"附加图 亮斑{blob}px@{center}"))

    log(f"建库纯度体检: kept 帧里 {bank_spots} 帧含亮斑（这些帧的特征进了影子库）")
    log(f"测试集体检: dropped 帧里 {test_spots} 帧真含亮斑（其余是模糊/黑条等质量剔除）")
    return bank, test


# ---------------------------------------------------------------------------
# 配置评估
# ---------------------------------------------------------------------------


def evaluate(name, pooling, bank_patches, test_patches, test_meta, log):
    all_features = np.concatenate(bank_patches)
    img_idx = np.concatenate([np.full(len(p), i, dtype=np.int32)
                              for i, p in enumerate(bank_patches)])
    rng = np.random.default_rng(RANDOM_SEED)
    selected = rng.choice(len(all_features),
                          size=max(1, round(len(all_features) * CORESET_RATIO)),
                          replace=False)
    memory = all_features[selected]
    memory_img = img_idx[selected]

    # 留一法正常分数（与生产 _max_score 同逻辑）
    normal_scores = []
    for i, queries in enumerate(bank_patches):
        others = memory[memory_img != i]
        distances, _ = Nearest(others).search(queries)
        normal_scores.append(float(distances.max()))
    threshold = max(normal_scores) * THRESHOLD_SCALE

    results = []
    for (label, note), queries in zip(test_meta, test_patches):
        distances, _ = Nearest(memory).search(queries)
        top = float(distances.max())
        row, col = np.unravel_index(int(distances.argmax()), GRID)
        results.append((label, note, top, top > threshold, row, col))

    reported = sum(1 for r in results if r[3])
    log(f"\n--- 配置 {name}（{'3×3池化' if pooling else '无池化'}）---")
    log(f"影子库: {len(bank_patches)} 帧 · patch {len(all_features)} · memory {len(memory)}")
    log(f"正常分数: max {max(normal_scores):.3f} / p95 {np.percentile(normal_scores, 95):.3f}"
        f" / 中位 {np.median(normal_scores):.3f} → 阈值 {threshold:.3f}")
    for label, note, top, hit, row, col in results:
        log(f"  {label:<20} 分数 {top:.3f}  [{'报出' if hit else '漏 '}]"
            f"  最高分 patch({row},{col})   {note}")
    log(f"测试帧报出 {reported}/{len(results)}")
    return threshold, reported, len(results)


def main():
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path.home() / "Downloads/front_20261104_091413.mp4"
    extras = [Path(p) for p in sys.argv[2:]] or [Path.home() / "Downloads/000027.jpg"]

    def log(msg):
        print(msg, flush=True)

    if target.is_dir():
        log(f"批次目录: {target}")
        bank_frames, test_frames = load_batch(target, extras, log)
    else:
        log(f"视频: {target}")
        bank_frames, test_frames = load_video(target, extras, log)

    # 帧数太多就均匀抽样，控制留一法耗时
    if len(bank_frames) > MAX_BANK_FRAMES:
        step = len(bank_frames) / MAX_BANK_FRAMES
        bank_frames = [bank_frames[round(i * step)] for i in range(MAX_BANK_FRAMES)]
    if len(bank_frames) < 2 or not test_frames:
        raise RuntimeError(
            f"影子库 {len(bank_frames)} 帧 / 测试 {len(test_frames)} 帧，没法跑")

    log(f"影子库 {len(bank_frames)} 帧 · 测试 {len(test_frames)} 帧")

    # 每个分辨率只提一遍特征，A/B 共用 320，C/D 共用 640
    extractor = ShadowExtractor()
    raw_bank, raw_test, grid = {}, {}, None
    for width, height in ((320, 180), (640, 360)):
        prep = lambda img: cv2.resize(img, (width, height),
                                      interpolation=cv2.INTER_AREA)  # noqa: E731
        raw_bank[width] = [(label, extractor.extract(prep(img)))
                           for label, img, _ in bank_frames]
        raw_test[width] = [(label, extractor.extract(prep(img)))
                           for label, img, _ in test_frames]
        grid = (raw_bank[width][0][1][0].shape[0], raw_bank[width][0][1][0].shape[1])
        log(f"已提特征 {width}×{height}（patch 网格 {grid[0]}×{grid[1]}）")

    global GRID
    GRID = grid

    summary = {}
    for name, pooling, key in (
        ("A 生产现状", True, 320),
        ("B 320无池化", False, 320),
        ("C 640+池化", True, 640),
        ("D 640无池化", False, 640),
    ):
        bank_patches = [fuse_variant(l2, l3, pooling) for _, (l2, l3) in raw_bank[key]]
        test_patches = [fuse_variant(l2, l3, pooling) for _, (l2, l3) in raw_test[key]]
        test_meta = [(label, note) for label, _, note in test_frames]
        summary[name] = evaluate(name, pooling, bank_patches, test_patches,
                                 test_meta, log)

    log("\n===== 汇总 =====")
    log(f"{'配置':<14}{'阈值':>8}{'报出':>10}")
    for name, (thr, rep, total) in summary.items():
        log(f"{name:<14}{thr:>8.3f}{rep:>6}/{total}")


GRID = None

if __name__ == "__main__":
    main()
