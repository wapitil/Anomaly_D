"""相机调试与录制：持续自动曝光，适应前后相机不同光照。

移植自 AGV08/tools/app.py，保留原功能（抓拍配对、预览、ffmpeg 直采录制、相机体检）。
与生产 main.py 无关，只做现场调试；预览/录制/体检都会独占摄像头。

目录约定（配置与录制产物都在项目根，不在 tools 里面）:
    项目根/data/camera_tool/camera_config.json   相机配对配置
    项目根/data/camera_tool/videos/              录制出的原视频
"""

import argparse
import base64
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime

import cv2
from flask import Flask, Response, jsonify, render_template, request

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

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TOOLS_DIR)  # 项目根（tools 的上一级）
CONFIG_DIR = os.path.join(ROOT_DIR, "data", "camera_tool")  # 调试配置单独放
CONFIG_FILE = os.path.join(CONFIG_DIR, "camera_config.json")
VIDEO_DIR = os.path.join(CONFIG_DIR, "videos")  # 原视频统一放这里

os.makedirs(CONFIG_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)

app = Flask(__name__, template_folder=os.path.join(TOOLS_DIR, "templates"))

# 采集档位不写死：开流前问相机支持哪些 MJPG 档位，取 1080p 下的最高可用档。
# 硬写 1920x1080@25 时，一台只声明 30fps 的相机会被逼着凑一个不存在的档位，
# 结果是协商反复、帧间隔抖、录出来的文件时长也跟着歪。
PREVIEW_SIZE = (1280, 720)
PREVIEW_FPS = 15  # 预览推流帧率


def pick_mode(path):
    """相机自适应档位；读不到档位表时退回兜底值，不让功能直接不可用。"""
    try:
        return camera_doctor.pick_mode(path) or camera_doctor.FALLBACK_MODE
    except Exception:  # noqa: BLE001 - 设备探测失败只能是"用兜底值继续"
        log.exception("探测相机档位失败，使用兜底档位: %s", path)
        return camera_doctor.FALLBACK_MODE


class Camera:
    def __init__(self):
        self.cap = None
        self.path = None
        self.mode = None
        self.running = False
        self.lock = threading.Lock()
        self.frame = None
        self.jpeg_buf = None
        self.seq = 0
        self._loop_thread = None

    # ---------------- 底层 V4L2 控制 ----------------
    def set_v4l2(self, path, ctrl, val):
        r = subprocess.run(
            ["v4l2-ctl", "-d", path, "-c", f"{ctrl}={val}"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if r.returncode:
            raise RuntimeError(f"相机参数设置失败 {ctrl}={val}: {r.stderr.strip()}")

    def get_v4l2(self, path, ctrl):
        """读取硬件当前生效的真实参数值"""
        r = subprocess.run(
            ["v4l2-ctl", "-d", path, "-C", ctrl], capture_output=True, text=True
        )
        m = re.search(rf"{ctrl}:\s*(\d+)", r.stdout)
        return int(m.group(1)) if m else None

    def reset_and_init_hw(self, path):
        # 显式设置支持的控制项；本机 v4l2-ctl 不支持 --reset-controls。
        # 清单在 camera_doctor 里，体检结束写回的也是同一份，避免两处走偏。
        for ctrl, value in camera_doctor.DEFAULT_CONTROLS.items():
            self.set_v4l2(path, ctrl, value)

    def open(self, path):
        if self.path == path and self.cap and self.cap.isOpened():
            return True
        self.close()
        mode = pick_mode(path)
        cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        if not cap.isOpened():
            log.error("打不开设备: %s", path)
            return False
        w, h = mode["size"]
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, max(1, int(round(mode["fps"]))))
        try:
            # 格式协商后设置，避免打开设备时 ISP 重置控制项。
            self.reset_and_init_hw(path)
        except (RuntimeError, subprocess.SubprocessError, OSError):
            log.exception("初始化相机参数失败: %s", path)
            cap.release()
            return False
        log.info(
            "设备已就绪（MJPG %s @ %gfps，%s）: %s",
            mode["size_text"],
            mode["fps"],
            "相机声明" if mode.get("source") == "v4l2" else "兜底档位",
            path,
        )

        self.cap, self.path, self.mode, self.running = cap, path, mode, True
        self._loop_thread = threading.Thread(target=self._loop, daemon=True)
        self._loop_thread.start()
        return True

    def close(self):
        self.running = False
        if self._loop_thread and self._loop_thread.is_alive():
            self._loop_thread.join(timeout=0.6)
        if self.cap:
            self.cap.release()
        self.cap = self.path = self.frame = self.jpeg_buf = None
        self.mode = None
        log.info("相机已安全释放")

    # ---------------- 抓帧与录制核心循环 ----------------
    def _loop(self):
        n, t0 = 0, time.time()
        while self.running and self.cap and self.cap.isOpened():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                continue

            with self.lock:
                self.frame = frame
                self.seq += 1
                # 预先做预览分辨率的压缩缓存，减轻 HTTP 路由压力。
                # 相机档位比预览还小时不放大：放大只是白花 CPU，画质还不会变好。
                fh, fw = frame.shape[:2]
                scale = min(PREVIEW_SIZE[0] / fw, PREVIEW_SIZE[1] / fh, 1.0)
                preview_frame = (
                    frame
                    if scale >= 1.0
                    else cv2.resize(frame, (int(fw * scale), int(fh * scale)))
                )
                ok_enc, buf = cv2.imencode(
                    ".jpg", preview_frame, [cv2.IMWRITE_JPEG_QUALITY, 80]
                )
                if ok_enc:
                    self.jpeg_buf = buf.tobytes()

            n += 1
            if time.time() - t0 >= 5:
                log.info(f"抓帧 {n / (time.time() - t0):.1f} fps")
                n, t0 = 0, time.time()

    def snapshot(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def get_latest_jpeg(self):
        with self.lock:
            return self.jpeg_buf

    # ---------------- 录制 ----------------
    def remux(self, name):
        if not name or not name.endswith(".avi") or not shutil.which("ffmpeg"):
            return
        src, dst = (
            os.path.join(VIDEO_DIR, name),
            os.path.join(VIDEO_DIR, name[:-4] + ".mp4"),
        )
        r = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-c", "copy", dst],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            os.remove(src)
            log.info(f"已转封装: {os.path.basename(dst)}")


cam = Camera()
rec = Recorder()  # 录制不走 cv2 编码，交给 ffmpeg 原样搬 JPEG 流


# ---------------- 设备与配置 ----------------
def scan_devices():
    out, base = [], "/dev/v4l/by-path"
    if os.path.exists(base):
        for n in sorted(os.listdir(base)):
            if "video-index0" in n:
                p = os.path.join(base, n)
                m = re.search(r"usb-\d+:([0-9.]+):", n)
                dev = os.path.basename(os.path.realpath(p))
                out.append(
                    {"path": p, "label": f"USB {m.group(1) if m else ''} [{dev}]"}
                )
    if not out:
        out = [
            {"path": f"/dev/{d}", "label": f"节点 [{d}]"}
            for d in sorted(os.listdir("/dev"))
            if d.startswith("video") and d[5:].isdigit()
        ]
    return out


def load_cfg():
    try:
        with open(CONFIG_FILE, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
    except Exception:
        log.exception("配置文件读取失败，按空配置处理")
        return {}


def cam_path(direction):
    return load_cfg().get("1" if direction == "front" else "2")


def parse_ip_addr(text):
    """解析 `ip -4 -o addr show` → [(网卡, IP, 前缀长度)]。"""
    addrs = []
    for line in text.splitlines():
        m = re.match(r"\d+:\s+(\S+)\s+inet\s+(\d+\.\d+\.\d+\.\d+)/(\d+)", line)
        if m:
            addrs.append((m.group(1), m.group(2), int(m.group(3))))
    return addrs


def local_ipv4s():
    """本机所有 IPv4 地址。Flask 横幅只打默认路由那一张网卡，双网段现场会误导。"""
    try:
        r = subprocess.run(
            ["ip", "-4", "-o", "addr", "show"],
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (subprocess.SubprocessError, OSError):
        return []
    return [a for a in parse_ip_addr(r.stdout) if not a[1].startswith("127.")]


def iface_label(ifname):
    if ifname.startswith(("eth", "enp", "eno")):
        return "有线"
    if ifname.startswith("wl"):
        return "WiFi"
    return ""


# ---------------- 路由 ----------------
@app.route("/")
def index():
    # 规格文案不写死帧率：每台相机支持的档位不同，开流时才知道用哪一档
    spec = "MJPG 自适应档位"
    return render_template(
        "index.html",
        devices=scan_devices(),
        config=load_cfg(),
        spec=spec,
        video_dir=VIDEO_DIR,
    )


@app.route("/api/pair/capture", methods=["POST"])
def pair_capture():
    dev_path = request.form.get("path")

    # 1. 开启自动曝光模式并让 ISP 自适应测光
    if not cam.open(dev_path):
        return jsonify({"status": "error", "msg": "无法打开设备，可能被占用"})

    # 持续采集时等待自动测光收敛；不读取缓存曝光值作为手动目标。
    time.sleep(3.0)

    frame = cam.snapshot()
    if frame is None:
        return jsonify({"status": "error", "msg": "抓拍超时"})

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    b64 = base64.b64encode(buf.tobytes()).decode()

    return jsonify({"status": "success", "image_data": f"data:image/jpeg;base64,{b64}"})


@app.route("/api/pair/save", methods=["POST"])
def pair_save():
    m = request.get_json() or {}
    data = load_cfg()

    # 保存路径
    for k, v in (("1", "front"), ("2", "rear")):
        if v in m:
            data[k] = m[v]

    # 旧曝光缓存不是自动曝光实际值，不再保存或复用。
    data.pop("front_exp", None)
    data.pop("rear_exp", None)

    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    log.info(f"配置已更新并固化: {data} -> {CONFIG_FILE}")
    return jsonify(
        {"status": "success", "msg": "相机配对已保存，预览和录制使用自动曝光"}
    )


@app.route("/api/stream/start", methods=["POST"])
def stream_start():
    d = request.form.get("direction") or "front"
    # 优先用页面当前选中的设备；没传才回退到保存过的配对配置。
    p = request.form.get("path") or cam_path(d)
    if not p:
        return jsonify(
            {
                "status": "error",
                "msg": f"尚未配置{'前' if d == 'front' else '后'}相机（先选设备，或抓拍后点保存配对）",
            }
        )

    if cam.open(p):
        return jsonify({"status": "success", "msg": "实时流已连接（自动曝光）"})
    return jsonify({"status": "error", "msg": f"打开设备失败: {p}"})


@app.route("/api/stream/stop", methods=["POST"])
def stream_stop():
    cam.close()
    return jsonify({"status": "success", "msg": "实时流已断开"})


@app.route("/video_feed")
def video_feed():
    def gen():
        last_seq = -1
        while cam.running:
            if cam.seq != last_seq:
                jpg = cam.get_latest_jpeg()
                if jpg:
                    last_seq = cam.seq
                    try:
                        yield (
                            b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                    except GeneratorExit:
                        break
            time.sleep(1 / PREVIEW_FPS)

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/record/start", methods=["POST"])
def record_start():
    d = request.form.get("direction") or "front"
    # 同预览：用当前选中的设备，配置只作为回退。
    p = request.form.get("path") or cam_path(d)
    if not p:
        return jsonify({"status": "error", "msg": "尚未配置该相机（先选设备，或抓拍后点保存配对）"})

    # ffmpeg 要独占设备，先放掉 Python 侧那个句柄（顺带停掉预览）
    cam.close()
    mode = pick_mode(p)

    # 相机参数必须在 ffmpeg 接手之前写完。流跑起来以后再 v4l2-ctl -c 改控制项，
    # UVC 驱动会重置视频流，ffmpeg 已排队的 buffer 全部失效，报的就是
    # ioctl(VIDIOC_QBUF): Bad file descriptor —— 录制直接废掉。
    try:
        cam.reset_and_init_hw(p)
    except (RuntimeError, subprocess.SubprocessError, OSError):
        log.warning("录制前写相机参数失败，按设备当前值录制: %s", p)

    name = f"{d}_{datetime.now():%Y%m%d_%H%M%S}.avi"
    ok, msg = rec.start(p, os.path.join(VIDEO_DIR, name), mode["size"], mode["fps"])
    if not ok:
        return jsonify({"status": "error", "msg": msg})

    log.info(
        "直采录制开始 -> %s（MJPG %s @ %gfps）", name, mode["size_text"], mode["fps"]
    )
    return jsonify({"status": "success", "msg": f"开始录制 {name}", "filename": name})


@app.route("/api/record/stop", methods=["POST"])
def record_stop():
    ok, info = rec.stop()
    name = os.path.basename(rec.path or "")
    path = os.path.join(VIDEO_DIR, name) if name else ""

    if not ok:
        # 出错也要把文件位置报出来：多半还剩半截能打开的文件，别让人找不到
        return jsonify({"status": "error", "msg": f"{info}（文件：{path}）"})

    cam.remux(name)
    final = os.path.join(VIDEO_DIR, name[:-4] + ".mp4") if name.endswith(".avi") else path
    if not os.path.exists(final):
        final = path
    log.info(f"录制结束 {name}: {info}s -> {final}")
    return jsonify(
        {
            "status": "success",
            "msg": f"录制结束，用时 {info} 秒，已保存 {final}",
            "path": final,
        }
    )


@app.route("/api/doctor", methods=["POST"])
def doctor():
    """相机体检。检测自己开关设备，所以先放掉预览那个句柄。"""
    d = request.form.get("direction") or "front"
    # 同预览/录制：优先用页面当前选中的设备。
    p = request.form.get("path") or cam_path(d)
    if not p:
        return jsonify(
            {
                "status": "error",
                "msg": f"尚未配置{'前' if d == 'front' else '后'}相机（先选设备，或抓拍后点保存配对）",
            }
        )
    if rec.running:  # 录制由 ffmpeg 独占设备，插进来只会测出一堆打不开
        return jsonify({"status": "error", "msg": "录制中不能体检，先停录制"})

    other = cam_path("rear" if d == "front" else "front")
    cam.close()
    report = camera_doctor.run(p, other)
    log.info("体检完成 %s：%s", p, "；".join(report["verdict"]))
    return jsonify({"status": "success", **report})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="相机调试与录制 Web 工具")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8080)))
    args = parser.parse_args()

    log.info(
        f"相机调试台启动 {args.host}:{args.port} | "
        "MJPG 自适应档位（开流时按相机声明的最高可用档）"
    )
    log.info(f"配置文件: {CONFIG_FILE}")
    log.info(f"录制目录: {VIDEO_DIR}")
    # Flask 的横幅只打一张网卡的地址（它只取默认路由出口），多网段现场会误导，
    # 所以监听地址自己列一遍，以这张表为准。
    addrs = local_ipv4s()
    if addrs:
        log.info(f"监听 {args.host}:{args.port}，以下地址都能访问，哪个通就用哪个：")
        for ifname, ip, prefix in addrs:
            log.info(
                f"    http://{ip}:{args.port}    {iface_label(ifname)} {ifname} {ip}/{prefix}"
            )
        log.info("（下面 Flask 自带横幅只会列其中一张网卡，以本表为准）")
    else:
        log.info(f"监听 {args.host}:{args.port}（列不出网卡地址，用 ip addr 自查）")
    try:
        app.run(host=args.host, port=args.port, threaded=True)
    finally:
        cam.close()
