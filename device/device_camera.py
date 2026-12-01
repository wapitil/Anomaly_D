"""V4L2 相机层：全项目所有 v4l2-ctl 设备操作的唯一入口。

从下到上三层，调用方按需取用：
  - 命令封装：v4l2_text()（永不抛错，用于探测/读取）和 run_v4l2()（失败抛错，用于写入）
  - 参数与档位：DEFAULT_CONTROLS / apply_controls（生产固定曝光）、pick_mode（选档）、
    read_ctrl / set_ctrl / ctrl_ranges / clamp_ctrl（控制项）、
    set_format / read_actual_mode（分辨率与帧率）、mjpg_modes / parse_formats（能力表）
  - 原始流：RawMjpegStream，MJPG 直通，不解码、不重编码；iter_mjpeg_frames 是
    它的生成器版本，给需要逐帧消费的采集脚本用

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
import os
import re
import subprocess
import threading
import time
from collections import deque

LOG = logging.getLogger("camera")

JPEG_START = b"\xff\xd8"
JPEG_END = b"\xff\xd9"
READ_CHUNK = 64 * 1024
BUFFER_COUNT = 4

CONTROL_RE = re.compile(
    r"^\s*(?P<name>[a-zA-Z0-9_]+)\s+0x[0-9a-fA-F]+\s+\((?P<type>[^)]+)\)\s+:\s*(?P<body>.*)$"
)
FIELD_RE = re.compile(r"(\w+)=(-?\d+)")


# ---------------- 命令封装 ----------------
def v4l2_text(device, *args, timeout=8):
    """跑一条 v4l2-ctl，stdout 和 stderr 合并返回（报错信息常在 stderr）。

    任何失败（命令不存在、超时、设备不在）都返回空串，让探测方自己兜底。
    """
    try:
        r = subprocess.run(
            ["v4l2-ctl", "-d", device, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return (r.stdout or "") + (r.stderr or "")
    except (subprocess.SubprocessError, OSError):
        return ""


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


# ---------------- 控制项（曝光、增益、白平衡……） ----------------
def read_ctrl(device, name):
    """读单个控制项的当前值，读不到返回 None。"""
    m = re.search(rf"{name}:\s*(-?\d+)", v4l2_text(device, "-C", name))
    return int(m.group(1)) if m else None


def set_ctrl(device, name, value):
    v4l2_text(device, "-c", f"{name}={value}")


def ctrl_ranges(device):
    """解析 `--list-ctrls`，返回 {控件名: (min, max, step)}。

    不同相机同一个控件的量程差很远（exposure_time_absolute 有的到 2500，
    有的只有 50），照抄固定值可能直接被拒，所以写之前先问量程。
    """
    out = {}
    for line in v4l2_text(device, "--list-ctrls").splitlines():
        m = re.match(r"\s*(\w+)\s+0x[0-9a-fA-F]+\s+\(\w+\)\s*:\s*(.*)$", line)
        if not m:
            continue
        name, tail = m.group(1), m.group(2)

        def num(key):
            mm = re.search(rf"{key}=(-?\d+)", tail)
            return int(mm.group(1)) if mm else None

        out[name] = (num("min"), num("max"), num("step"))
    return out


def clamp_ctrl(value, rng):
    """把值夹进相机量程，并按 step 对齐。量程读不到就原样返回。"""
    if not rng:
        return value
    lo, hi, step = rng
    if lo is None or hi is None:
        return value
    v = max(lo, min(hi, value))
    if step and step > 1:
        v = lo + ((v - lo) // step) * step
    return int(v)


# ---------------- 生产固定参数 ----------------
# 曝光/增益固定，是为了"同一批布在不同时间拍出来的像素值也一致"：自动曝光会
# 随环境光缓慢漂移，normal bank 存的是学习时那套亮度，检测时亮度一变，patch
# 特征整体偏移，误报就来了。
#
# 为什么是 2ms：实拍扫描（灯关闭、纯环境光）实测——2ms 均值 ~100 无过曝，
# 5ms 已有 0.7% 像素顶白，10ms 过曝 90%。曝光越短拖影越短（拖影 = 布速 × 曝光），
# 高光余量也越大。若以后重新开市电灯，曝光要回到 10ms 的整数倍（50Hz 防频闪）。
DEFAULT_CONTROLS = {
    "auto_exposure": 1,  # 1=手动。必须先切手动，曝光/增益才写得进去
    "exposure_time_absolute": 20,  # 单位 100µs → 2ms
    "gain": 100,  # 曝光到顶就用增益补亮度；再高噪点明显，别超过 128
    "brightness": 0,
    "contrast": 2,
    "saturation": 43,
    "hue": 0,
    "gamma": 108,
    "sharpness": 5,
    "white_balance_automatic": 1,
    "power_line_frequency": 1,
    "backlight_compensation": 0,
}

# 写入顺序：曝光模式必须先切，否则后面两项会被自动曝光覆盖掉
CONTROL_ORDER = ("auto_exposure", "exposure_time_absolute", "gain")

PREFER_SIZE = (1920, 1080)  # 首选分辨率
FPS_CEIL = 30.0  # 请求上限：再高 USB2 送不动，多要只会掉帧
FALLBACK_MODE = {"width": 1920, "height": 1080, "fps": 25}  # 读不到档位表的兜底


def apply_controls(device):
    """把 DEFAULT_CONTROLS 写进设备，超出量程的值自动夹住。

    必须在开流之前调用：流跑起来后再改控制项，UVC 驱动会重置视频流。

    返回 (实际写入的值, 问题说明)。问题里既有"写不进去"也有"被量程夹掉"——
    后者必须说出来：2ms 曝光在最高只到 1ms 的相机上会被写成 1ms，画面亮度
    就跟预期差一截，而这种差异在日志里看不出来。
    """
    ranges = ctrl_ranges(device)
    written, issues = {}, []
    order = [n for n in CONTROL_ORDER if n in DEFAULT_CONTROLS]
    order += [n for n in DEFAULT_CONTROLS if n not in order]
    for name in order:
        want = DEFAULT_CONTROLS[name]
        value = clamp_ctrl(want, ranges.get(name))
        set_ctrl(device, name, value)
        got = read_ctrl(device, name)
        if value != want:
            issues.append(f"{name}(想 {want}，超量程按 {value} 写)")
        elif got is None:
            # 读不回就不算写成功：可能没有 v4l2-ctl，也可能这项是只写控件。
            # 静默当成功最坏——固定曝光没生效却看不出任何异常。
            issues.append(f"{name}(写入后读不回，未确认)")
        elif got != value:
            issues.append(f"{name}(想 {value}，实际 {got})")
        else:
            written[name] = value
    return written, issues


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


# ---------------- 档位与格式 ----------------
def read_actual_mode(device, fallback=(None, None, None)):
    """设备当前实际生效的 (width, height, fps)，读不到返回 fallback。

    设完必须读回来：相机到底接受了什么，只能问它自己。
    """
    try:
        output = run_v4l2(device, ["--get-fmt-video", "--get-parm"], False)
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


def set_format(device, width, height, fps):
    """设 MJPG 分辨率与帧率，读回实际生效值返回 (w, h, fps)。

    请求值一定要落在相机声明过的档位上（见 mjpg_modes），否则驱动只能
    自己凑，帧间隔和文件时长都会跟着歪。
    """
    width, height, fps = int(width), int(height), int(fps)
    run_v4l2(
        device,
        [
            "--set-fmt-video",
            f"width={width},height={height},pixelformat=MJPG",
            "--set-parm",
            str(fps),
        ],
    )
    return read_actual_mode(device, (width, height, fps))


def parse_formats(text):
    """解析 --list-formats-ext 输出，返回 {fmt: {size: [fps, ...]}}。"""
    out, fmt, size = {}, None, None
    for raw in text.splitlines():
        s = raw.strip()
        m = re.match(r"\[\d+\]:\s*'(\w+)'", s)
        if m:
            fmt, size = m.group(1), None
            out.setdefault(fmt, {})
            continue
        m = re.match(r"Size: Discrete (\d+x\d+)", s)
        if m and fmt:
            size = m.group(1)
            out[fmt].setdefault(size, [])
            continue
        m = re.search(r"\(([\d.]+) fps\)", s)
        if m and fmt and size:
            out[fmt][size].append(float(m.group(1)))
    return out


def mjpg_modes(device):
    """相机自己声明了哪些 MJPG 档位，返回 [{width, height, fps}]。

    顺序按面积降序、同面积帧率降序，前端下拉框直接用。读不到就返回空列表，
    由调用方决定兜底——宁可少一层猜测，也不要硬塞一个相机没声明的档位。
    """
    try:
        text = run_v4l2(device, ["--list-formats-ext"], check=False)
    except (subprocess.SubprocessError, OSError):
        return []

    modes = []
    for size_text, fps_list in parse_formats(text).get("MJPG", {}).items():
        width, height = (int(v) for v in size_text.split("x"))
        for fps in fps_list:
            mode = {"width": width, "height": height, "fps": int(round(fps))}
            if mode not in modes:
                modes.append(mode)

    modes.sort(key=lambda m: (-m["width"] * m["height"], -m["fps"]))
    return modes


def pick_mode(device):
    """从相机自己声明的 MJPG 档位里挑一套工作参数，读不到返回 FALLBACK_MODE。

    分辨率优先 1920x1080，没有就取 1920 宽以内面积最大的；帧率取该分辨率
    声明值里不超过 FPS_CEIL 的最高档。换一台只支持 1080p@15 的相机，15fps
    就是它的正常值，所以不写死具体帧率。
    """
    modes = mjpg_modes(device)
    if not modes:
        return dict(FALLBACK_MODE)

    fitting = [m for m in modes if m["width"] <= PREFER_SIZE[0]] or modes
    largest = max(m["width"] * m["height"] for m in fitting)
    same_size = [m for m in fitting if m["width"] * m["height"] == largest]
    usable = [m for m in same_size if m["fps"] <= FPS_CEIL] or same_size
    return max(usable, key=lambda m: m["fps"])


# ---------------- 原始 MJPG 流 ----------------
def iter_mjpeg_frames(process):
    """从 `v4l2-ctl --stream-to=-` 的输出里逐个切出完整 JPEG 帧（生成器）。

    按 FFD8/FFD9 切分，半帧留在 buffer 里等下次；垃圾字节直接丢弃。
    """
    buffer = bytearray()
    while True:
        chunk = process.stdout.read(READ_CHUNK)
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
        self.width, self.height, self.fps = set_format(self.device, width, height, fps)
        if prepare is not None:
            prepare()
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
    def _read_loop(self):
        for frame in iter_mjpeg_frames(self.process):
            with self.condition:
                self.latest = frame
                self.sequence += 1
                self.received += 1
                self.frame_times.append(time.monotonic())
                self.condition.notify_all()
            if not self.running:
                break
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

# ---------------- 相机参数预设（原 pipeline/config.py 的相机部分） ----------------

# 必须先写曝光模式，再写曝光时间和增益
CONTROL_ORDER = (
    "auto_exposure",
    "exposure_time_absolute",
    "gain",
    "white_balance_automatic",
    "power_line_frequency",
)


def active_preset(config):
    """返回 (名称, 控制项字典)；环境变量优先于配置文件。"""
    camera_cfg = config["camera"]
    name = os.environ.get("ANOMALY_PRESET") or camera_cfg.get("preset")
    presets = camera_cfg.get("presets", {})
    if name not in presets:
        raise KeyError(f"unknown camera preset: {name}; available: {sorted(presets)}")
    return name, presets[name]


def apply_camera_preset(device, controls):
    """把预设写进相机，返回 (写入值, 问题列表)。

    复用 camera.py 的量程解析和读回校验；读不回的控制项不算生效。
    """
    ranges = camera.ctrl_ranges(device)
    order = [name for name in CONTROL_ORDER if name in controls]
    order += [name for name in controls if name not in order]
    written, issues = {}, []
    for name in order:
        want = int(controls[name])
        value = camera.clamp_ctrl(want, ranges.get(name))
        camera.set_ctrl(device, name, value)
        got = camera.read_ctrl(device, name)
        if value != want:
            issues.append(f"{name}(超量程，按 {value} 写入)")
        elif got is None:
            issues.append(f"{name}(写入后读不回，未确认)")
        elif got != value:
            issues.append(f"{name}(想 {value}，实际 {got})")
        else:
            written[name] = value
    if issues:
        LOG.warning("相机预设写入问题: %s", "; ".join(issues))
    return written, issues


def open_camera(config):
    """按配置打开 MJPG 流；控制项在起流前写入。"""
    camera_cfg = config["camera"]
    name, controls = active_preset(config)

    def prepare():
        apply_camera_preset(camera_cfg["device"], controls)

    stream = camera.RawMjpegStream(
        str(camera_cfg["device"]),
        width=int(camera_cfg["width"]),
        height=int(camera_cfg["height"]),
        fps=int(camera_cfg["fps"]),
    )
    stream.configure(
        int(camera_cfg["width"]),
        int(camera_cfg["height"]),
        int(camera_cfg["fps"]),
        prepare=prepare,
    )
    LOG.info("相机已打开，预设=%s，设备=%s", name, camera_cfg["device"])
    return stream, name
