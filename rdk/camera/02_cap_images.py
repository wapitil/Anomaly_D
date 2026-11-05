import argparse
import logging
import queue
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

RDK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = RDK_DIR.parent
sys.path.insert(0, str(RDK_DIR))
sys.path.insert(0, str(REPO_ROOT))

from hardware.device import START_PIN, STOP_PIN, cleanup_gpio, start_position_monitor

from core.vision.fabric import prepare_camera_jpeg, warm_up_opencv

JPEG_START = b"\xff\xd8"
JPEG_END = b"\xff\xd9"

logger = logging.getLogger("capture_images")
gpio_initialized = False


# 步骤 1: 初始化开始和停止限位器，使用物理引脚编号。
def start_capture_switches(event_queue, start_pin, stop_pin):
    global gpio_initialized

    start_position_monitor(
        event_queue,
        start_pin=start_pin,
        stop_pin=stop_pin,
        start_event="开始拍照",
        stop_event="停止拍照",
    )
    gpio_initialized = True
    print(f"1. GPIO 已初始化: START_PIN={start_pin}, STOP_PIN={stop_pin}")


def run_v4l2(device, args, check=True):
    result = subprocess.run(
        ["v4l2-ctl", "-d", device, *args], text=True, capture_output=True, timeout=8
    )
    if check and result.returncode:
        message = result.stderr or result.stdout or "v4l2-ctl failed"
        raise RuntimeError(message.strip())
    return result.stdout


def read_actual_mode(device):
    output = run_v4l2(device, ["--get-fmt-video", "--get-parm"], False)

    width, height, fps = None, None, None
    size_match = re.search(r"Width/Height\s*:\s*(\d+)\s*/\s*(\d+)", output)
    fps_match = re.search(r"Frames per second\s*:\s*([0-9.]+)", output)

    if size_match:
        width = int(size_match.group(1))
        height = int(size_match.group(2))
    if fps_match:
        fps = round(float(fps_match.group(1)))

    return width, height, fps


# 步骤 3: 设置相机为校准需要的 MJPEG 分辨率。
def configure_camera(device, width, height, fps):
    run_v4l2(
        device,
        [
            "--set-fmt-video",
            f"width={width},height={height},pixelformat=MJPG",
            "--set-parm",
            str(fps),
        ],
    )

    actual_width, actual_height, actual_fps = read_actual_mode(device)
    if actual_width != width or actual_height != height:
        raise RuntimeError(
            f"摄像头没有切到 {width}x{height}，当前实际是 {actual_width}x{actual_height}"
        )

    print(
        f"3. 相机模式已设置: {actual_width}x{actual_height} @ {actual_fps or fps} FPS"
    )


def iter_mjpeg_frames(process):
    buffer = bytearray()

    while True:
        chunk = process.stdout.read(64 * 1024)
        if not chunk:
            break

        buffer.extend(chunk)
        while True:
            start = buffer.find(JPEG_START)
            if start < 0:
                buffer.clear()
                break

            end = buffer.find(JPEG_END, start + 2)
            if end < 0:
                if start:
                    del buffer[:start]
                break

            frame = bytes(buffer[start : end + 2])
            del buffer[: end + 2]
            yield frame


# 步骤 4-6: 每次 START_PIN 到 STOP_PIN 算一趟，完成两趟后结束。
def capture_images(
    device,
    output_dir,
    mask_dir,
    target_trips,
    warmup_frames,
    interval_seconds,
    start_delay_seconds,
    event_queue,
    fabric_points,
    color_threshold,
    safety_margin,
):
    command = ["v4l2-ctl", "-d", device, "--stream-mmap", "--stream-to=-"]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
    )

    saved = 0
    seen = 0
    next_save_time = time.monotonic()
    capturing = False
    capture_start_time = None
    trip_frame = 0
    completed_trips = 0

    print("4. 等待 START_PIN 触发...")

    try:
        for frame in iter_mjpeg_frames(process):
            try:
                while True:
                    event = event_queue.get_nowait()
                    if event == "开始拍照":
                        if capturing or capture_start_time is not None:
                            continue
                        capture_start_time = time.monotonic() + start_delay_seconds
                        print(
                            f"5. 第 {completed_trips + 1}/{target_trips} 趟 START_PIN "
                            f"已触发，等待 {start_delay_seconds} 秒后开始拍照"
                        )
                    elif event == "停止拍照" and capturing:
                        capturing = False
                        seen = 0
                        completed_trips += 1
                        print(
                            f"6. 第 {completed_trips}/{target_trips} 趟完成，"
                            f"本趟保存 {trip_frame} 张，累计保存 {saved} 张"
                        )
                        if completed_trips >= target_trips:
                            print(f"6. 已完成目标 {target_trips} 趟，结束采集")
                            return saved
                        print("4. 等待下一次 START_PIN 触发...")
                    elif event == "停止拍照" and capture_start_time is not None:
                        capture_start_time = None
                        print("6. 等待期间触发 STOP_PIN，本趟已取消")
            except queue.Empty:
                pass

            if capture_start_time is not None:
                if time.monotonic() < capture_start_time:
                    continue

                capturing = True
                capture_start_time = None
                seen = 0
                trip_frame = 0
                next_save_time = time.monotonic()
                print(f"5. 等待结束，开始第 {completed_trips + 1}/{target_trips} 趟")

            if not capturing:
                continue

            seen += 1
            if seen <= warmup_frames:
                continue

            now = time.monotonic()
            if now < next_save_time:
                continue

            next_save_time = now + interval_seconds
            trip_frame += 1

            try:
                prepared = prepare_camera_jpeg(
                    frame,
                    True,
                    fabric_points,
                    color_threshold,
                    safety_margin=safety_margin,
                )
                image_output, mask_output, mode, fabric_ratio, border_ratio = prepared
            except ValueError as exc:
                logger.error("本趟第 %d 张处理失败，跳过: %s", trip_frame, exc)
                continue

            saved += 1
            image_path = output_dir / f"{saved:04d}.jpg"
            mask_path = mask_dir / f"{saved:04d}.png"
            image_path.write_bytes(image_output)
            mask_path.write_bytes(mask_output)

            print(
                f"5. 保存图片 {saved:04d}: {image_path} "
                f"(第 {completed_trips + 1}/{target_trips} 趟第 {trip_frame} 张, "
                f"{mode}, "
                f"布面 {fabric_ratio:.1%})"
            )

        error_message = process.stderr.read().decode(errors="replace").strip()
        if process.wait(timeout=1) != 0:
            raise RuntimeError(error_message or "摄像头视频流意外停止")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    return saved


def parse_args():
    parser = argparse.ArgumentParser(description="采集 ONNX 校准图片")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--start-pin", type=int, default=START_PIN)
    parser.add_argument("--stop-pin", type=int, default=STOP_PIN)
    return parser.parse_args()


def main():
    args = parse_args()

    target_trips = 2
    width = 1920
    height = 1080
    fps = 60
    warmup_frames = 10
    interval_seconds = 0.5
    start_delay_seconds = 11
    fabric_points = [(1500, 500)]
    color_threshold = 24

    safety_margin = 2  # 向内迁移的距离
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = Path(__file__).resolve().parent / "images" / timestamp
    output_dir = session_dir
    mask_dir = session_dir / "masks"

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    if args.start_pin == args.stop_pin:
        raise ValueError("START_PIN 和 STOP_PIN 不能使用同一个引脚")

    event_queue = queue.Queue()
    start_capture_switches(event_queue, args.start_pin, args.stop_pin)

    # 步骤 2: 为本次采集创建单独的图片目录。
    print(f"2. 准备输出目录: {session_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    configure_camera(args.device, width, height, fps)
    warm_up_opencv()
    print("4. OpenCV 已预热，准备等待 START_PIN")

    saved = capture_images(
        args.device,
        output_dir,
        mask_dir,
        target_trips,
        warmup_frames,
        interval_seconds,
        start_delay_seconds,
        event_queue,
        fabric_points,
        color_threshold,
        safety_margin,
    )

    # 步骤 7: 输出本次实际采集数量和保存位置。
    print(f"7. 完成: 共完成 {target_trips} 趟，保存 {saved} 张图片到 {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n用户停止采集")
        raise SystemExit(0)
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        raise SystemExit(1)
    finally:
        if gpio_initialized:
            cleanup_gpio()
