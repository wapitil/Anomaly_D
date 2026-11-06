"""整条推理链路的独立测试——不吃生产摄像头，直接喂视频或图片序列。

跑法（板端仓库根目录）:
    python3 tools/infer_test.py --video /path/record.mp4
    python3 tools/infer_test.py --video /path/record.mp4 --every 15
    python3 tools/infer_test.py --images data/normal
    python3 tools/infer_test.py --camera --seconds 40

用途:
    1. 验证 bank 加载 → 布面判断 → BPU 提特征 → 最近邻 → 出图 整条链路
    2. 逐帧打印分数时间线，顺带测单帧推理耗时（决定检测节奏用）
    3. 原型验证"瞬态亮点过滤": 相邻检测帧里异常框位移大的判为疑似飞絮

判别逻辑（原型，供观察，不接生产）:
    连续 >=3 次检测异常框都在同一片区域（位移 <= --jump）→ 持续异常，疑似真缺陷
    异常框一出现就大幅位移或只出现一次          → 瞬态亮点，疑似飞絮误报
"""

import argparse
import logging
import math
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.vision.detect import VisionDetector

REPO_ROOT = Path(__file__).resolve().parents[1]

logger = logging.getLogger("infer_test")


def iter_video(video_path, every):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"视频打开失败: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if index % every == 0:
            yield index / fps, frame
        index += 1
    cap.release()


def iter_images(image_dir):
    paths = sorted(
        p
        for p in Path(image_dir).iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not paths:
        raise RuntimeError(f"目录里没有图片: {image_dir}")
    for order, path in enumerate(paths):
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            logger.warning("图片读取失败，跳过: %s", path)
            continue
        yield float(order), frame


def iter_camera(every, seconds):
    from core.vision.camera import open_camera

    cap = open_camera()
    start = time.monotonic()
    deadline = start + seconds if seconds else None
    index = 0
    try:
        while deadline is None or time.monotonic() < deadline:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if index % every == 0:
                yield time.monotonic() - start, frame
            index += 1
    finally:
        cap.release()


def classify_streak(streak, jump):
    """一个异常串的结论：帧数够多算持续，一闪而过算瞬态。"""
    count = len(streak["centers"])
    drift = math.dist(streak["centers"][0], streak["centers"][-1])
    if count >= 3:
        return f"持续异常（{count} 帧，漂移 {drift:.0f}px）→ 疑似真缺陷，人工确认"
    if drift > jump:
        return f"瞬态亮点（{count} 帧，漂移 {drift:.0f}px）→ 疑似飞絮，可忽略"
    return (
        f"偶发异常（{count} 帧，漂移 {drift:.0f}px）→ 帧数不足，"
        "先按真缺陷走人工确认，别自动放行"
    )


def main():
    parser = argparse.ArgumentParser(description="整条推理链路独立测试")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video", help="输入视频文件路径")
    group.add_argument("--images", help="输入图片目录")
    group.add_argument("--camera", action="store_true", help="直接用板载摄像头")
    parser.add_argument(
        "--bank", default=str(REPO_ROOT / "models" / "current_memory_bank.npz")
    )
    parser.add_argument("--out", default=str(REPO_ROOT / "data" / "infer_test"))
    parser.add_argument(
        "--every", type=int, default=15, help="每 N 帧检测一次（30fps 下 15≈0.5s）"
    )
    parser.add_argument("--seconds", type=float, help="camera 模式最长运行秒数")
    parser.add_argument(
        "--jump",
        type=float,
        default=300.0,
        help="相邻异常框位移超过该值（原图像素）判为瞬态亮点",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = VisionDetector(bank=args.bank, pending_dir=out_dir)
    detector.load()

    if args.video:
        frames = iter_video(args.video, args.every)
    elif args.images:
        frames = iter_images(args.images)
    else:
        frames = iter_camera(args.every, args.seconds)

    counts = {"anomaly": 0, "normal": 0, "skipped": 0}
    durations = []
    streaks = []  # 每个异常串: {"centers": [(x,y)...], "times": [...]}
    last_center = None
    gap = 0  # 距上一次异常隔了几次检测（中间夹的正常/跳过帧数）

    try:
        for t, frame in frames:
            started = time.perf_counter()
            result = detector.detect_frame(frame)
            durations.append(time.perf_counter() - started)
            counts[result["status"]] += 1

            if result["status"] == "anomaly":
                left, top, right, bottom = result["anomaly_box"]
                center = ((left + right) / 2.0, (top + bottom) / 2.0)
                if last_center is not None and gap <= 1 and streaks:
                    streaks[-1]["centers"].append(center)
                    streaks[-1]["times"].append(t)
                else:
                    streaks.append({"centers": [center], "times": [t]})
                last_center = center
                gap = 0
                logger.info(
                    "t=%7.2f  异常  score=%.4f/%.4f  box=%s",
                    t,
                    result["score"],
                    result["threshold"],
                    result["anomaly_box"],
                )
            elif result["status"] == "normal":
                gap += 1
                logger.info(
                    "t=%7.2f  正常  score=%.4f/%.4f",
                    t,
                    result["score"],
                    result["threshold"],
                )
            else:
                gap += 1
                logger.info(
                    "t=%7.2f  跳过  布面不足 model=%.1f%% valid=%d",
                    t,
                    result["model_ratio"] * 100,
                    result["valid_patch_count"],
                )
    finally:
        detector.close()

    if durations:
        durations.sort()
        logger.info(
            "推理耗时: 平均 %.0fms  中位 %.0fms  最慢 %.0fms（共 %d 帧）",
            sum(durations) / len(durations) * 1000,
            durations[len(durations) // 2] * 1000,
            durations[-1] * 1000,
            len(durations),
        )
    logger.info("统计: %s", counts)

    logger.info("异常串判别（位移阈值 %.0fpx，检测间隔 %d 帧）:", args.jump, args.every)
    for streak in streaks:
        logger.info(
            "  t=%.2f~%.2f  %s",
            streak["times"][0],
            streak["times"][-1],
            classify_streak(streak, args.jump),
        )
    if not streaks:
        logger.info("  本轮没有异常串")


if __name__ == "__main__":
    main()
