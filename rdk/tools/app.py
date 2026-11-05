"""相机调试台：抓拍配对、实时预览、录制、体检、画面参数。

裁剪过的 AGV08 调试工具，加了华虹现场要的东西：
  - 预览走 camera/stream.py 的原始 MJPG 直通，浏览器自己解 JPEG，板端零解码；
  - 抓拍直接拿直通流里的 JPEG 字节，不经过 cv2；
  - 录制交给 ffmpeg 直采（-c:v copy），不重新编码；
  - 体检交给 camera_doctor，八项挨个过。

三者都独占摄像头，所以在路由层用一把锁串起来：谁在跑，另一个就只能排队或先被停掉。

目录约定（配置与录制产物都在项目根，不在 tools 里面）:
    rdk/data/camera_tool/camera_config.json   相机配对配置
    rdk/data/camera_tool/videos/              录制出的原视频
"""

import argparse
import base64
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request

TOOLS_DIR = Path(__file__).resolve().parent
RDK_DIR = TOOLS_DIR.parent  # 项目根（rdk/）
if str(RDK_DIR) not in sys.path:
    sys.path.insert(0, str(RDK_DIR))

from camera.stream import RawMjpegStream, V4L2Controls, mjpg_modes

try:  # 包内导入：python3 -m tools.app
    from . import camera_doctor
    from .recorder import Recorder
except ImportError:  # 直接运行：cd tools && python3 app.py
    import camera_doctor
    from recorder import Recorder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("CAMERA")

CONFIG_DIR = RDK_DIR / "data" / "camera_tool"  # 调试配置单独放
CONFIG_FILE = CONFIG_DIR / "camera_config.json"
VIDEO_DIR = CONFIG_DIR / "videos"  # 原视频统一放这里

CONFIG_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, template_folder=str(TOOLS_DIR / "templates"))

# 抓拍时相机刚开流，等一小会儿让 ISP/编码器出几帧稳定画面
CAPTURE_SETTLE = 1.0

# ---------------- 相机占用状态 ----------------
# 同一时刻只允许一个东西用相机：预览流、ffmpeg 录制、体检、抓拍。
_lock = threading.Lock()
_stream = None  # RawMjpegStream | None，当前预览/抓拍用的流
_device = None  # 当前占用/最近使用的设备节点
_mode = None  # 当前档位 {"width","height","fps"}
_busy = None  # 体检这类长任务占着相机时置一个说明文字

cam = Recorder()  # 录制不走 cv2 编码，交给 ffmpeg 原样搬 JPEG 流


# ---------------- 设备与档位 ----------------
def scan_devices():
    out, base = [], "/dev/v4l/by-path"
    if os.path.exists(base):
        for name in sorted(os.listdir(base)):
            if "video-index0" in name:
                path = os.path.join(base, name)
                match = re.search(r"usb-\d+:([0-9.]+):", name)
                dev = os.path.basename(os.path.realpath(path))
                out.append(
                    {
                        "path": path,
                        "label": f"USB {match.group(1) if match else ''} [{dev}]",
                    }
                )
    if not out:
        out = [
            {"path": f"/dev/{d}", "label": f"节点 [{d}]"}
            for d in sorted(os.listdir("/dev"))
            if d.startswith("video") and d[5:].isdigit()
        ]
    return out


def default_mode(device):
    """默认档位沿用生产口径（camera_doctor.pick_mode：1080p + 帧率上限 30fps）。"""
    try:
        mode = camera_doctor.pick_mode(device)
    except Exception:  # noqa: BLE001 - 探测失败只能是"用兜底档位继续"
        log.exception("探测相机档位失败: %s", device)
        mode = None
    if not mode:
        mode = camera_doctor.FALLBACK_MODE
    return {
        "width": mode["size"][0],
        "height": mode["size"][1],
        "fps": int(round(mode["fps"])),
    }


def modes_for(device):
    """下拉框的档位表：相机自己声明的 MJPG 档，读不到才退回默认那一档。"""
    modes = mjpg_modes(device) if device and os.path.exists(device) else []
    return modes or [default_mode(device or "/dev/video0")]


def tune(device):
    """开流前写死曝光/增益。固定曝光是布面检测的前提，理由见 camera_doctor。"""
    try:
        written, failed = camera_doctor.apply_controls(device)
    except (RuntimeError, subprocess.SubprocessError, OSError):
        log.exception("初始化相机参数失败: %s", device)
        return
    if failed:
        # 单项写不进去不该让整台设备不可用（有些相机没有 gain）
        log.warning("部分相机参数没写进去: %s", "；".join(failed))
    if written.get("exposure_time_absolute"):
        log.info(
            "曝光已固定: %sµs，gain=%s",
            written["exposure_time_absolute"] * 100,
            written.get("gain"),
        )


def open_stream(device, mode=None):
    """开一路直通流。调用方必须持有 _lock。"""
    global _stream, _device, _mode
    close_stream()
    mode = mode or default_mode(device)
    stream = RawMjpegStream(device, mode["width"], mode["height"], mode["fps"])
    stream.configure(
        mode["width"],
        mode["height"],
        mode["fps"],
        prepare=lambda: tune(device),
    )
    _stream, _device, _mode = stream, device, mode
    log.info(
        "预览已开流: %s（MJPG %sx%s @ %sfps）",
        device,
        stream.width,
        stream.height,
        stream.fps,
    )
    return stream


def close_stream():
    global _stream
    if _stream is not None:
        _stream.stop()
        _stream = None
        log.info("相机已释放")


def snapshot_status(device=None, with_controls=True):
    """给前端的状态快照：相机、档位表、控制项。

    控制项要额外跑一次 v4l2-ctl，前端每 3 秒轮询状态时不必带（with_controls=False），
    只在进出页面、改完参数时取一次，省得采样期间一直有子进程抢 CPU。
    """
    device = device or _device
    controls = []
    if with_controls and device and os.path.exists(device):
        try:
            controls = V4L2Controls(device).list_controls()
        except (RuntimeError, subprocess.SubprocessError, OSError):
            log.exception("读取相机控制项失败: %s", device)
    if _stream is not None:
        camera = _stream.status()
    else:
        camera = {
            "running": False,
            "device": device,
            "width": (_mode or {}).get("width"),
            "height": (_mode or {}).get("height"),
            "fps": (_mode or {}).get("fps"),
            "received_fps": 0.0,
            "frames": 0,
            "error": None,
        }
    return {
        "camera": camera,
        "modes": modes_for(device),
        "controls": controls,
        "busy": _busy,
    }


# ---------------- 配置 ----------------
def load_cfg():
    try:
        with open(CONFIG_FILE, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
    except Exception:  # noqa: BLE001 - 配置坏了不该让整个页面打不开
        log.exception("配置文件读取失败，按空配置处理")
        return {}


def cam_path(direction):
    return load_cfg().get("1" if direction == "front" else "2")


def reminder(direction):
    side = "前" if direction == "front" else "后"
    return f"尚未配置{side}相机（先选设备，或抓拍后点保存配对）"


# ---------------- 本机网络 ----------------
def parse_ip_addr(text):
    """解析 `ip -4 -o addr show` → [(网卡, IP, 前缀长度)]。"""
    addrs = []
    for line in text.splitlines():
        match = re.match(r"\d+:\s+(\S+)\s+inet\s+(\d+\.\d+\.\d+\.\d+)/(\d+)", line)
        if match:
            addrs.append((match.group(1), match.group(2), int(match.group(3))))
    return addrs


def local_ipv4s():
    """本机所有 IPv4 地址。Flask 横幅只打默认路由那一张网卡，双网段现场会误导。"""
    try:
        result = subprocess.run(
            ["ip", "-4", "-o", "addr", "show"],
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (subprocess.SubprocessError, OSError):
        return []
    return [a for a in parse_ip_addr(result.stdout) if not a[1].startswith("127.")]


def iface_label(ifname):
    if ifname.startswith(("eth", "enp", "eno")):
        return "有线"
    if ifname.startswith("wl"):
        return "WiFi"
    return ""


# ---------------- 路由 ----------------
@app.route("/")
def index():
    return render_template(
        "index.html",
        devices=scan_devices(),
        config=load_cfg(),
        spec="MJPG 原始直通",
        video_dir=VIDEO_DIR,
    )


@app.route("/api/status")
def api_status():
    full = request.args.get("full") == "1"
    return jsonify(snapshot_status(request.args.get("path"), with_controls=full))


@app.route("/api/mode", methods=["POST"])
def api_mode():
    """切档位。已经开流的话顺手用新档位重开。"""
    data = request.get_json(force=True, silent=True) or {}
    try:
        mode = {
            "width": int(data["width"]),
            "height": int(data["height"]),
            "fps": int(data["fps"]),
        }
    except (KeyError, TypeError, ValueError):
        return jsonify({"status": "error", "msg": "档位参数不完整"})

    with _lock:
        device = data.get("path") or _device
        if not device:
            return jsonify({"status": "error", "msg": "先选设备"})
        if _busy:
            return jsonify({"status": "error", "msg": f"{_busy}中，稍后再切档位"})
        try:
            open_stream(device, mode)
        except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
            return jsonify({"status": "error", "msg": f"切换失败: {exc}"})
    return jsonify({"status": "success", **snapshot_status(device)})


@app.route("/api/controls", methods=["POST"])
def api_controls():
    """批量写控制项。改曝光会重置 UVC 流，所以写完把流重开一次。"""
    data = request.get_json(force=True, silent=True) or {}
    values = data.get("controls")
    if not isinstance(values, dict):
        return jsonify({"status": "error", "msg": "controls 必须是一个对象"})

    with _lock:
        device = data.get("path") or _device
        if not device:
            return jsonify({"status": "error", "msg": "先选设备"})
        try:
            V4L2Controls(device).set_controls(values)
            if _stream is not None:
                _stream.stop()
                _stream.start()
        except (RuntimeError, ValueError, subprocess.SubprocessError, OSError) as exc:
            return jsonify({"status": "error", "msg": f"参数写入失败: {exc}"})
    log.info("相机参数已更新: %s", values)
    return jsonify({"status": "success", **snapshot_status(device)})


@app.route("/api/control", methods=["POST"])
def api_control():
    """单项写控制项。"""
    data = request.get_json(force=True, silent=True) or {}
    if "name" not in data or "value" not in data:
        return jsonify({"status": "error", "msg": "缺少 name/value"})
    data["controls"] = {str(data["name"]): data["value"]}
    return api_controls()


@app.route("/api/pair/capture", methods=["POST"])
def pair_capture():
    device = request.form.get("path")
    if not device:
        return jsonify({"status": "error", "msg": "先选设备"})
    if _busy:
        return jsonify({"status": "error", "msg": f"{_busy}中，稍后再抓拍"})

    with _lock:
        try:
            if _stream is not None and _device == device:
                frame = _stream.snapshot()
            else:
                stream = open_stream(device)
                # 曝光是固定的，没有 AEC 要收敛，等一会儿让编码器出几帧稳定画面
                time.sleep(CAPTURE_SETTLE)
                frame = stream.snapshot()
        except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
            return jsonify({"status": "error", "msg": f"无法打开设备: {exc}"})

    if frame is None:
        return jsonify({"status": "error", "msg": "抓拍超时，相机没出图"})
    b64 = base64.b64encode(frame).decode()
    return jsonify(
        {"status": "success", "image_data": f"data:image/jpeg;base64,{b64}"}
    )


@app.route("/api/pair/save", methods=["POST"])
def pair_save():
    payload = request.get_json(force=True, silent=True) or {}
    data = load_cfg()

    for key, side in (("1", "front"), ("2", "rear")):
        if side in payload:
            data[key] = payload[side]

    # 旧曝光缓存不是自动曝光实际值，不再保存或复用。
    data.pop("front_exp", None)
    data.pop("rear_exp", None)

    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    log.info("配置已更新并固化: %s -> %s", data, CONFIG_FILE)
    return jsonify(
        {"status": "success", "msg": "相机配对已保存，预览和录制使用固定曝光"}
    )


@app.route("/api/stream/start", methods=["POST"])
def stream_start():
    direction = request.form.get("direction") or "front"
    # 优先用页面当前选中的设备；没传才回退到保存过的配对配置。
    device = request.form.get("path") or cam_path(direction)
    if not device:
        return jsonify({"status": "error", "msg": reminder(direction)})
    if _busy:
        return jsonify({"status": "error", "msg": f"{_busy}中，稍后再预览"})

    with _lock:
        try:
            open_stream(device)
        except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
            return jsonify({"status": "error", "msg": f"打开设备失败: {exc}"})
    return jsonify({"status": "success", "msg": "实时流已连接（原始 MJPG 直通）"})


@app.route("/api/stream/stop", methods=["POST"])
def stream_stop():
    with _lock:
        close_stream()
    return jsonify({"status": "success", "msg": "实时流已断开"})


@app.route("/video_feed")
def video_feed():
    """把直通流里的最新一帧原样转给浏览器，不解码也不重编码。"""

    def frames():
        sequence = 0
        while True:
            if _stream is None:
                break
            stream = _stream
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


@app.route("/api/record/start", methods=["POST"])
def record_start():
    direction = request.form.get("direction") or "front"
    device = request.form.get("path") or cam_path(direction)
    if not device:
        return jsonify({"status": "error", "msg": reminder(direction)})
    if _busy:
        return jsonify({"status": "error", "msg": f"{_busy}中，稍后再录制"})

    with _lock:
        # ffmpeg 要独占设备，先放掉 Python 侧那个流（顺带停掉预览）
        was_mode = _mode if _device == device else None
        close_stream()
        mode = was_mode or default_mode(device)
        tune(device)

        name = f"{direction}_{datetime.now():%Y%m%d_%H%M%S}.avi"
        ok, msg = cam.start(
            device,
            str(VIDEO_DIR / name),
            (mode["width"], mode["height"]),
            mode["fps"],
        )
    if not ok:
        return jsonify({"status": "error", "msg": msg})

    log.info(
        "直采录制开始 -> %s（MJPG %sx%s @ %sfps）",
        name,
        mode["width"],
        mode["height"],
        mode["fps"],
    )
    return jsonify({"status": "success", "msg": f"开始录制 {name}", "filename": name})


@app.route("/api/record/stop", methods=["POST"])
def record_stop():
    if not cam.running:
        return jsonify({"status": "error", "msg": "当前没有录制任务"})
    ok, info = cam.stop()
    name = os.path.basename(cam.path or "")
    path = str(VIDEO_DIR / name) if name else ""

    if not ok:
        # 出错也要把文件位置报出来：多半还剩半截能打开的文件，别让人找不到
        return jsonify({"status": "error", "msg": f"{info}（文件：{path}）"})

    remux(name)
    final = str(VIDEO_DIR / (name[:-4] + ".mp4")) if name.endswith(".avi") else path
    if not os.path.exists(final):
        final = path
    log.info("录制结束 %s: %ss -> %s", name, info, final)
    return jsonify(
        {
            "status": "success",
            "msg": f"录制结束，用时 {info} 秒，已保存 {final}",
            "path": final,
        }
    )


def remux(name):
    """录像先写 .avi（ffmpeg 直采最稳），停录后无损转封装成 mp4。"""
    if not name or not name.endswith(".avi") or not shutil.which("ffmpeg"):
        return
    src = VIDEO_DIR / name
    dst = VIDEO_DIR / (name[:-4] + ".mp4")
    result = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c", "copy", str(dst)],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        src.unlink()
        log.info("已转封装: %s", dst.name)


@app.route("/api/doctor", methods=["POST"])
def doctor():
    """相机体检。检测自己开关设备，所以先放掉预览那个句柄。"""
    global _busy
    direction = request.form.get("direction") or "front"
    device = request.form.get("path") or cam_path(direction)
    if not device:
        return jsonify({"status": "error", "msg": reminder(direction)})
    if cam.running:  # 录制由 ffmpeg 独占设备，插进来只会测出一堆打不开
        return jsonify({"status": "error", "msg": "录制中不能体检，先停录制"})
    if _busy:
        return jsonify({"status": "error", "msg": f"{_busy}中，稍后再体检"})

    other = cam_path("rear" if direction == "front" else "front")
    with _lock:
        close_stream()
        _busy = "体检"
    try:
        report = camera_doctor.run(device, other)
    finally:
        with _lock:
            _busy = None
    log.info("体检完成 %s：%s", device, "；".join(report["verdict"]))
    return jsonify({"status": "success", **report})


def main():
    parser = argparse.ArgumentParser(description="相机调试与录制 Web 工具")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8080)))
    args = parser.parse_args()

    log.info(
        "相机调试台启动 %s:%s | 预览走原始 MJPG 直通（不解码）", args.host, args.port
    )
    log.info("配置文件: %s", CONFIG_FILE)
    log.info("录制目录: %s", VIDEO_DIR)
    # Flask 的横幅只打一张网卡的地址（它只取默认路由出口），多网段现场会误导，
    # 所以监听地址自己列一遍，以这张表为准。
    addrs = local_ipv4s()
    if addrs:
        log.info("监听 %s:%s，以下地址都能访问，哪个通就用哪个：", args.host, args.port)
        for ifname, ip, prefix in addrs:
            log.info(
                "    http://%s:%s    %s %s %s/%s",
                ip,
                args.port,
                iface_label(ifname),
                ifname,
                ip,
                prefix,
            )
        log.info("（下面 Flask 自带横幅只会列其中一张网卡，以本表为准）")
    else:
        log.info("监听 %s:%s（列不出网卡地址，用 ip addr 自查）", args.host, args.port)
    try:
        app.run(host=args.host, port=args.port, threaded=True)
    finally:
        with _lock:
            close_stream()


if __name__ == "__main__":
    main()
