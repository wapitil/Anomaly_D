"""V4L2 相机采集层：原始 MJPG 直通，不解码、不重编码。

为什么不走 cv2.VideoCapture：板端实测 1080p MJPG 软解一帧约 65ms（cv2 read
只能到 15fps），而预览根本不需要像素——浏览器自己会解 JPEG。这里只做字节搬运：
`v4l2-ctl --stream-mmap` 把相机吐出来的 JPEG 原样写到 stdout，Python 线程切出
完整帧、只留最新那份；预览、抓拍、帧率统计全部复用这份字节。

buffer 数量用 4（不是 1）：实测 1080p MJPG 下 buffer=4 可稳定 60fps，buffer=1
在消费端有 Python 开销时吞吐直接掉一半到 30fps。buffer 是抗抖动用的，不是提帧率
用的——4 个 buffer 意味着最多 4/60≈67ms 的帧延迟，预览无所谓。

写相机控制项（曝光/增益）必须在开流之前：UVC 驱动在流跑起来后被改控制项会重置
视频流，v4l2-ctl 这边表现就是流断掉。所以 configure() 留了 prepare 回调，在
"设完格式、还没起流"的窗口里写参数。
"""

import logging
import re
import subprocess
import threading
import time
from collections import deque

LOG = logging.getLogger("camera.stream")

JPEG_START = b"\xff\xd8"
JPEG_END = b"\xff\xd9"
READ_CHUNK = 64 * 1024
BUFFER_COUNT = 4

CONTROL_RE = re.compile(
    r"^\s*(?P<name>[a-zA-Z0-9_]+)\s+0x[0-9a-fA-F]+\s+\((?P<type>[^)]+)\)\s+:\s*(?P<body>.*)$"
)
FIELD_RE = re.compile(r"(\w+)=(-?\d+)")
FMT_RE = re.compile(r"\[\d+\]:\s*'(\w+)'")
SIZE_RE = re.compile(r"Size:\s*Discrete\s+(\d+)x(\d+)")
FPS_RE = re.compile(r"\(([\d.]+)\s*fps\)")


def run_v4l2(device, args, check=True, timeout=8):
    """跑一条 v4l2-ctl。check=False 时把失败当"读不到"处理，不抛。"""
    result = subprocess.run(
        ["v4l2-ctl", "-d", device, *args],
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if check and result.returncode:
        raise RuntimeError(
            (result.stderr or result.stdout or "v4l2-ctl failed").strip()
        )
    return result.stdout


# ---------------- 相机控制项 ----------------
class V4L2Controls:
    """读写 V4L2 控制项（曝光、增益、白平衡……），供调试页调参用。"""

    def __init__(self, device):
        self.device = device

    def list_controls(self):
        output = run_v4l2(self.device, ["--list-ctrls-menus"], check=False)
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
        pairs = []
        for name, value in values.items():
            # 直接拼进命令行，名字只允许字母数字下划线
            if not re.match(r"^[a-zA-Z0-9_]+$", name):
                raise ValueError("invalid control name")
            pairs.append(f"{name}={int(value)}")
        if not pairs:
            raise ValueError("no controls supplied")
        run_v4l2(self.device, ["-c", ",".join(pairs)])
        return self.list_controls()


# ---------------- 档位探测 ----------------
def mjpg_modes(device):
    """相机自己声明了哪些 MJPG 档位，返回 [{width, height, fps}]。

    顺序按面积降序、同面积帧率降序，前端下拉框直接用。读不到就返回空列表，
    由调用方决定兜底——宁可少一层猜测，也不要硬塞一个相机没声明的档位。
    """
    try:
        output = run_v4l2(device, ["--list-formats-ext"], check=False)
    except (subprocess.SubprocessError, OSError):
        return []

    modes, fmt, size = [], None, None
    for raw in output.splitlines():
        line = raw.strip()
        match = FMT_RE.search(line)
        if match:
            fmt, size = match.group(1), None
            continue
        match = SIZE_RE.search(line)
        if match and fmt == "MJPG":
            size = (int(match.group(1)), int(match.group(2)))
            continue
        match = FPS_RE.search(line)
        if match and fmt == "MJPG" and size:
            mode = {
                "width": size[0],
                "height": size[1],
                "fps": int(round(float(match.group(1)))),
            }
            if mode not in modes:
                modes.append(mode)

    modes.sort(key=lambda m: (-m["width"] * m["height"], -m["fps"]))
    return modes


# ---------------- 原始 MJPG 流 ----------------
class RawMjpegStream:
    """把相机吐的 JPEG 帧原样搬出来，永远只保留最新一帧。

    消费端（HTTP 预览、抓拍）各自取最新帧，谁也拖不慢采集：读线程一直在排水，
    浏览器慢只会看到跳帧，不会把相机憋死。
    """

    def __init__(self, device, width=1920, height=1080, fps=30):
        self.device = device
        self.width, self.height, self.fps = int(width), int(height), int(fps)
        self.process = None
        self.thread = None
        self.running = False
        self.error = None
        self.latest = None
        self.sequence = 0
        self.received = 0
        self.frame_times = deque(maxlen=180)
        self.condition = threading.Condition()

    # --- 生命周期 ---
    def configure(self, width, height, fps, prepare=None):
        """设格式 → 写相机参数 → 起流。参数必须在起流前写完，见模块注释。"""
        width, height, fps = int(width), int(height), int(fps)
        if width < 1 or height < 1 or fps < 1 or fps > 120:
            raise ValueError("invalid video mode")

        self.stop()
        run_v4l2(
            self.device,
            [
                "--set-fmt-video",
                f"width={width},height={height},pixelformat=MJPG",
                "--set-parm",
                str(fps),
            ],
        )
        if prepare is not None:
            prepare()
        self.width, self.height, self.fps = self._read_actual_mode(
            (width, height, fps)
        )
        with self.condition:
            self.latest = None
            self.sequence = 0
            self.received = 0
            self.frame_times.clear()
            self.condition.notify_all()
        self.start()

    def start(self):
        if self.running:
            return
        self.process = subprocess.Popen(
            [
                "v4l2-ctl",
                "-d",
                self.device,
                f"--stream-mmap={BUFFER_COUNT}",
                "--stream-to=-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self.running = True
        self.error = None
        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=1)
            self.thread = None
        with self.condition:
            self.condition.notify_all()

    # --- 内部 ---
    def _read_actual_mode(self, fallback):
        """设完必须读回来：相机到底接受了什么，只能问它自己。"""
        try:
            output = run_v4l2(self.device, ["--get-fmt-video", "--get-parm"], False)
        except (subprocess.SubprocessError, OSError):
            return fallback
        width, height, fps = fallback
        size_match = re.search(r"Width/Height\s*:\s*(\d+)\s*/\s*(\d+)", output)
        fps_match = re.search(r"Frames per second\s*:\s*([0-9.]+)", output)
        if size_match:
            width, height = int(size_match.group(1)), int(size_match.group(2))
        if fps_match:
            fps = round(float(fps_match.group(1)))
        return width, height, fps

    def _read_loop(self):
        buffer = bytearray()
        while self.running and self.process and self.process.stdout:
            chunk = self.process.stdout.read(READ_CHUNK)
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
                with self.condition:
                    self.latest = frame
                    self.sequence += 1
                    self.received += 1
                    self.frame_times.append(time.monotonic())
                    self.condition.notify_all()
        if self.running:
            self.error = "camera stream stopped"
        self.running = False
        with self.condition:
            self.condition.notify_all()

    # --- 消费 ---
    def next_frame(self, last_sequence=0, timeout=2):
        with self.condition:
            self.condition.wait_for(
                lambda: self.sequence > last_sequence or not self.running, timeout
            )
            return self.sequence, self.latest

    def snapshot(self):
        """最新一帧的 JPEG 字节，没出图时返回 None。"""
        with self.condition:
            return self.latest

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
            "frames": self.received,
            "error": self.error,
        }
