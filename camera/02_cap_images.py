import argparse
import logging
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import Hobot.GPIO as GPIO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vision.fabric import prepare_camera_jpeg, warm_up_opencv

JPEG_START = b"\xff\xd8"
JPEG_END = b"\xff\xd9"
START_PIN = 5
STOP_PIN = 3

logger = logging.getLogger("capture_images")
last_position = None
position_lock = threading.Lock()
gpio_initialized = False


# 步骤 1: 初始化开始和停止限位器，使用物理引脚编号。
def setup_gpio(start_pin, stop_pin):
    global gpio_initialized

    GPIO.setmode(GPIO.BOARD)
    GPIO.setup(start_pin, GPIO.IN)
    GPIO.setup(stop_pin, GPIO.IN)
    gpio_initialized = True


def position_detect(channel, event_name, event_queue):
    global last_position

    while True:
        detected = GPIO.wait_for_edge(
            channel,
            GPIO.FALLING,
            bouncetime=200,
            timeout=1000,
        )
        if detected != channel:
            continue

        with position_lock:
            if channel == last_position:
                logger.info("重复触发，忽略: pin=%s", channel)
                continue
            last_position = channel

        logger.info("GPIO 触发: pin=%s, event=%s", channel, event_name)
        event_queue.put(event_name)


def check_all_device(event_queue, start_pin, stop_pin):
    setup_gpio(start_pin, stop_pin)
    threading.Thread(
        target=position_detect,
        args=(start_pin, "开始拍照", event_queue),
        daemon=True,
    ).start()
    threading.Thread(
        target=position_detect,
        args=(stop_pin, "停止拍照", event_queue),
        daemon=True,
    ).start()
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


# 步骤 4-6: START_PIN 延时后拍照，STOP_PIN 暂停并等待下一次行程。
def capture_images(
    device,
    output_dir,
    mask_dir,
    count,
    warmup_frames,
    interval_seconds,
    start_delay_seconds,
    event_queue,
    fabric_points,
    color_threshold,
    safety_margin,
    first_edge_frames,
    exit_edge_from,
):
    command = ["v4l2-ctl", "-d", device, "--stream-mmap", "--stream-to=-"]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0
    )

    saved = 0
    seen = 0
    next_save_time = time.monotonic()
    capturing = False
    capture_start_time = None
    trip_frame = 0

    print("4. 等待 START_PIN 触发...")

    try:
        for frame in iter_mjpeg_frames(process):
            try:
                while True:
                    event = event_queue.get_nowait()
                    if event == "开始拍照":
                        capture_start_time = time.monotonic() + start_delay_seconds
                        print(
                            f"5. START_PIN 已触发，等待 {start_delay_seconds} 秒后开始拍照"
                        )
                    elif event == "停止拍照" and (
                        capturing or capture_start_time is not None
                    ):
                        capturing = False
                        capture_start_time = None
                        seen = 0
                        print(
                            f"6. STOP_PIN 已触发，暂停拍照，已保存 {saved} 张；"
                            "等待下一次 START_PIN"
                        )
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
                print("5. 等待结束，开始拍照")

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
            check_fabric = (
                trip_frame <= first_edge_frames or trip_frame >= exit_edge_from
            )

            try:
                prepared = prepare_camera_jpeg(
                    frame,
                    check_fabric,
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
                f"5. 保存图片 {saved:03d}/{count}: {image_path} "
                f"(本趟第 {trip_frame} 张, {mode}, "
                f"布面 {fabric_ratio:.1%})"
            )

            if saved >= count:
                print(f"6. 已达到目标数量 {count} 张，结束采集")
                return saved
    finally:
        process.terminate()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()

    return saved


def parse_args():
    parser = argparse.ArgumentParser(description="采集 ONNX 校准图片")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--start-pin", type=int, default=START_PIN)
    parser.add_argument("--stop-pin", type=int, default=STOP_PIN)
    return parser.parse_args()


def main():
    args = parse_args()

    count = 65
    width = 1920
    height = 1080
    fps = 60
    warmup_frames = 10
    interval_seconds = 0.25
    start_delay_seconds = 11
    fabric_points = [(1500, 500)]
    color_threshold = 24

    safety_margin = 2  # 向内迁移的距离
    first_edge_frames = 3
    exit_edge_from = 60

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = Path("images") / timestamp
    output_dir = session_dir
    mask_dir = session_dir / "masks"

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    if args.start_pin == args.stop_pin:
        raise ValueError("START_PIN 和 STOP_PIN 不能使用同一个引脚")

    event_queue = queue.Queue()
    check_all_device(event_queue, args.start_pin, args.stop_pin)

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
        count,
        warmup_frames,
        interval_seconds,
        start_delay_seconds,
        event_queue,
        fabric_points,
        color_threshold,
        safety_margin,
        first_edge_frames,
        exit_edge_from,
    )

    # 步骤 7: 输出本次实际采集数量和保存位置。
    print(f"7. 完成: 共保存 {saved} 张图片到 {output_dir}")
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
            GPIO.cleanup()
