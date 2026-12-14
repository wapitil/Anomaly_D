"""按固定帧间隔采集正常布面图片。

从 MJPG 流逐帧计数，每 N 帧原样保存一张 JPEG（不解码、不重编码），
累计指定张数后写 manifest.json 并退出。

在项目根目录运行：
    python3 tools/capture_frames.py --every 10 --count 250
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import load_config
from device.device_camera import (
    BUFFER_COUNT,
    apply_camera_controls,
    iter_mjpeg_frames,
    set_format,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture one JPEG every N frames until the requested count is reached."
    )
    parser.add_argument("--every", type=int, default=10, help="capture one frame every N frames")
    parser.add_argument("--count", type=int, default=250, help="number of images to save")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: data/normal/<timestamp>)")
    parser.add_argument("--config", type=Path, default=None, help="config path (default: config/pipeline.json)")
    args = parser.parse_args()
    if args.every < 1 or args.count < 1:
        raise SystemExit("--every and --count must be positive")
    return args


def main():
    args = parse_args()
    config = load_config(args.config)
    camera = config["camera"]
    device = str(camera["device"])

    if args.out is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = config.resolve(config["paths"]["data_dir"]) / "normal" / stamp
    else:
        out = args.out if args.out.is_absolute() else ROOT / args.out
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    # 格式与控制项必须在起流前写入，顺序与 open_camera() 一致
    width, height, fps = set_format(device, camera["width"], camera["height"], camera["fps"])
    apply_camera_controls(device, camera.get("controls", {}))

    process = subprocess.Popen(
        [
            "v4l2-ctl", "-d", device,
            f"--stream-mmap={BUFFER_COUNT}", "--stream-to=-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
    )

    saved = 0
    seen = 0
    started = time.monotonic()
    print(f"device={device} mode={width}x{height}@{fps} every={args.every} count={args.count} out={out}", flush=True)
    try:
        for jpeg in iter_mjpeg_frames(process):
            seen += 1
            if (seen - 1) % args.every != 0:
                continue
            name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jpg"
            (out / name).write_bytes(jpeg)
            saved += 1
            if saved % 25 == 0 or saved == args.count:
                print(f"saved {saved}/{args.count} (frames={seen})", flush=True)
            if saved >= args.count:
                break
    finally:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    elapsed = time.monotonic() - started
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "device": device,
        "mode": {"width": width, "height": height, "fps": fps},
        "controls": camera.get("controls", {}),
        "every": args.every,
        "count": saved,
        "frames_seen": seen,
        "elapsed_seconds": round(elapsed, 1),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"finished: {saved} images, {seen} frames, {elapsed:.1f}s", flush=True)
    print(f"output: {out}", flush=True)
    if saved < args.count:
        raise SystemExit(f"stream ended early: {saved}/{args.count} images saved")


if __name__ == "__main__":
    main()
