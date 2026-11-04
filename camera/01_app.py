import argparse
import logging
import re
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request

LOG = logging.getLogger("camera_viewer")
CONTROL_RE = re.compile(
    r"^\s*(?P<name>[a-zA-Z0-9_]+)\s+0x[0-9a-fA-F]+\s+\((?P<type>[^)]+)\)\s+:\s*(?P<body>.*)$"
)
FIELD_RE = re.compile(r"(\w+)=(-?\d+)")


class V4L2Controls:
    def __init__(self, device):
        self.device = device

    def _run(self, args, check=True):
        result = subprocess.run(args, text=True, capture_output=True, timeout=8)
        if check and result.returncode:
            raise RuntimeError(
                (result.stderr or result.stdout or "v4l2-ctl failed").strip()
            )
        return result.stdout

    def list_controls(self):
        output = self._run(["v4l2-ctl", "-d", self.device, "--list-ctrls-menus"], False)
        controls, current = [], None
        for line in output.splitlines():
            match = CONTROL_RE.match(line)
            if match:
                body = match.group("body")
                fields = {k: int(v) for k, v in FIELD_RE.findall(body)}
                value_match = re.search(r"value=(-?\d+)(?:\s+\((.*?)\))?", body)
                flags_match = re.search(r"flags=([a-zA-Z0-9_,]+)", body)
                current = {
                    "name": match.group("name"),
                    "type": match.group("type"),
                    "min": fields.get("min"),
                    "max": fields.get("max"),
                    "step": fields.get("step", 1),
                    "default": fields.get("default"),
                    "value": int(value_match.group(1)) if value_match else None,
                    "value_label": value_match.group(2)
                    if value_match and value_match.group(2)
                    else None,
                    "flags": flags_match.group(1).split(",") if flags_match else [],
                    "menu": [],
                }
                controls.append(current)
                continue
            menu = re.match(r"^\s+(-?\d+):\s*(.+)$", line)
            if current and menu:
                current["menu"].append(
                    {"value": int(menu.group(1)), "label": menu.group(2).strip()}
                )
        return controls

    def set_control(self, name, value):
        return self.set_controls({name: value})

    def set_controls(self, values):
        controls = []
        for name, value in values.items():
            if not re.match(r"^[a-zA-Z0-9_]+$", name):
                raise ValueError("invalid control name")
            controls.append(f"{name}={int(value)}")
        if not controls:
            raise ValueError("no controls supplied")
        self._run(["v4l2-ctl", "-d", self.device, "-c", ",".join(controls)])
        return self.list_controls()


class RawMjpegStream:
    def __init__(self, device, width, height, fps):
        self.device, self.width, self.height, self.fps = device, width, height, fps
        self.process = None
        self.thread = None
        self.running = False
        self.condition = threading.Condition()
        self.latest = None
        self.sequence = 0
        self.received = 0
        self.frame_times = deque(maxlen=180)
        self.started_at = 0.0
        self.error = None

    def _run_v4l2(self, args, check=True):
        result = subprocess.run(
            ["v4l2-ctl", "-d", self.device, *args],
            text=True,
            capture_output=True,
            timeout=8,
        )
        if check and result.returncode:
            raise RuntimeError(
                (result.stderr or result.stdout or "v4l2-ctl failed").strip()
            )
        return result.stdout

    def _read_actual_mode(self, fallback):
        output = self._run_v4l2(["--get-fmt-video", "--get-parm"], False)
        width, height, fps = fallback
        size_match = re.search(r"Width/Height\s*:\s*(\d+)\s*/\s*(\d+)", output)
        fps_match = re.search(r"Frames per second\s*:\s*([0-9.]+)", output)
        if size_match:
            width, height = int(size_match.group(1)), int(size_match.group(2))
        if fps_match:
            fps = round(float(fps_match.group(1)))
        return width, height, fps

    def configure(self, width, height, fps):
        width, height, fps = int(width), int(height), int(fps)
        if width < 1 or height < 1 or fps < 1 or fps > 60:
            raise ValueError("invalid video mode")
        self.stop()
        self._run_v4l2(
            [
                "--set-fmt-video",
                f"width={width},height={height},pixelformat=MJPG",
                "--set-parm",
                str(fps),
            ]
        )
        self.width, self.height, self.fps = self._read_actual_mode(
            (width, height, fps)
        )
        with self.condition:
            self.latest = None
            self.sequence = 0
            self.frame_times.clear()
            self.condition.notify_all()
        self.start()

    def start(self):
        if self.running:
            return
        self.process = subprocess.Popen(
            ["v4l2-ctl", "-d", self.device, "--stream-mmap", "--stream-to=-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self.running = True
        self.started_at = time.monotonic()
        self.error = None
        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.process:
            self.process.terminate()
            self.process.wait()
            self.process = None
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=1)
        self.thread = None

    def _read_loop(self):
        buffer = bytearray()
        while self.running and self.process and self.process.stdout:
            chunk = self.process.stdout.read(64 * 1024)
            if not chunk:
                break
            buffer.extend(chunk)
            while True:
                start = buffer.find(b"\xff\xd8")
                if start < 0:
                    buffer.clear()
                    break
                end = buffer.find(b"\xff\xd9", start + 2)
                if end < 0:
                    if start:
                        del buffer[:start]
                    break
                frame = bytes(buffer[start : end + 2])
                del buffer[: end + 2]
                with self.condition:
                    self.latest = frame
                    self.sequence += 1
                    self.received += 1
                    self.frame_times.append(time.monotonic())
                    self.condition.notify_all()
        if self.running:
            self.error = "camera stream stopped"
        self.running = False

    def next_frame(self, last_sequence=0, timeout=2):
        with self.condition:
            self.condition.wait_for(
                lambda: self.sequence > last_sequence or not self.running, timeout
            )
            return self.sequence, self.latest

    def status(self):
        now = time.monotonic()
        while self.frame_times and self.frame_times[0] < now - 3:
            self.frame_times.popleft()
        received_fps = 0.0
        if len(self.frame_times) > 1:
            received_fps = (len(self.frame_times) - 1) / (
                self.frame_times[-1] - self.frame_times[0]
            )
        return {
            "running": self.running,
            "device": self.device,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "received_fps": round(received_fps, 1),
            "error": self.error,
        }


def create_app(stream, controls):
    app = Flask(__name__)
    modes = [
        {"width": 2592, "height": 1944, "fps": 50},
        {"width": 2560, "height": 1440, "fps": 60},
        {"width": 1920, "height": 1080, "fps": 60},
        {"width": 1280, "height": 960, "fps": 50},
        {"width": 1280, "height": 720, "fps": 60},
        {"width": 640, "height": 480, "fps": 50},
    ]

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/video_feed")
    def video_feed():
        def frames():
            sequence = 0
            while True:
                sequence, frame = stream.next_frame(sequence)
                if frame is None:
                    if not stream.running:
                        break
                    continue
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(frame)).encode()
                    + b"\r\n\r\n"
                    + frame
                    + b"\r\n"
                )

        return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/status")
    def status():
        return jsonify(
            {
                "camera": stream.status(),
                "controls": controls.list_controls(),
                "modes": modes,
            }
        )

    @app.post("/api/mode")
    def mode():
        data = request.get_json(force=True, silent=True) or {}
        requested = {
            "width": int(data["width"]),
            "height": int(data["height"]),
            "fps": int(data["fps"]),
        }
        if requested not in modes:
            raise ValueError("unsupported video mode")
        stream.configure(requested["width"], requested["height"], requested["fps"])
        return status()

    @app.post("/api/control")
    def control():
        data = request.get_json(force=True, silent=True) or {}
        updated = controls.set_control(str(data["name"]), int(data["value"]))
        return jsonify(
            {"camera": stream.status(), "controls": updated, "modes": modes}
        )

    @app.post("/api/controls")
    def update_controls():
        data = request.get_json(force=True, silent=True) or {}
        values = data.get("controls")
        if not isinstance(values, dict):
            raise ValueError("controls must be an object")
        updated = controls.set_controls(values)
        return jsonify(
            {"camera": stream.status(), "controls": updated, "modes": modes}
        )

    return app


def main():
    parser = argparse.ArgumentParser(description="Low CPU MJPEG camera viewer")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5011)
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args()
    if not Path(args.device).exists():
        raise SystemExit(f"camera device does not exist: {args.device}")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    stream = RawMjpegStream(args.device, args.width, args.height, args.fps)
    stream.configure(args.width, args.height, args.fps)
    try:
        create_app(stream, V4L2Controls(args.device)).run(
            args.host, args.port, threaded=True
        )
    finally:
        stream.stop()


if __name__ == "__main__":
    main()
