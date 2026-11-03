"""相机全面体检：跑一次，回答三个问题。

    1. 相机硬件到底能给多少帧？
    2. 给不到目标帧率的话，是曝光、链路，还是我们自己的处理循环？
    3. 录出来的视频时间轴对不对？

调用方（app.py）负责先释放设备：本模块自己开关设备，不跟别人抢。
函数只返回数据，不打印。体检会临时改曝光做对照，结束时把 DEFAULT_CONTROLS
整个写回，保证设备停在"app.py 打开时"的状态。
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time

import cv2

try:  # 包内导入：python3 -m tools.app
    from .recorder import Recorder
except ImportError:  # 直接运行：cd tools && python3 app.py
    from recorder import Recorder

# app.py 打开相机时写回的一套控制项，也是体检结束后的恢复目标。
# 放在这里而不是各写一份：改参数时只需要改这一处。
DEFAULT_CONTROLS = {
    "brightness": 0,
    "contrast": 2,
    "saturation": 43,
    "hue": 0,
    "gamma": 108,
    "sharpness": 5,
    "white_balance_automatic": 1,
    "power_line_frequency": 1,
    "backlight_compensation": 0,
    "auto_exposure": 3,  # 自动曝光，适应前后相机不同光照
}

# 目标帧率定 25：1080p MJPG 在 USB2 上实测只能到 26 左右，要 30 没意义，
# 而 25 是相机支持的整数档，驱动能给出精确的时间戳。
TARGET_FPS = 25.0
FPS_OK = 24.0  # 到这个数算达标，给抖动留余量
FPS_WARN = 20.0  # 低于这个数基本不可用
SAMPLE_SEC = 3.0  # 裸读采样时长
LOCKED_SEC = 2.0  # 锁曝光对照采样时长
SOLO_SEC = 1.5  # 后路单独跑基线
CONC_SEC = 2.0  # 双相机并发采样时长
REC_SEC = 3.0  # 录制时间轴核对时长
COST_ROUNDS = 8  # 单帧处理耗时测几轮
LOCKED_EXPOSURE = 166  # 16.6ms，远短于 25fps 的 40ms 帧周期，够做对照


# ---------------- 底层小工具 ----------------
def _v4l2(dev, *args, timeout=8):
    """跑一条 v4l2-ctl，stdout 和 stderr 合并返回（报错信息常在 stderr）。"""
    try:
        r = subprocess.run(
            ["v4l2-ctl", "-d", dev, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return (r.stdout or "") + (r.stderr or "")
    except (subprocess.SubprocessError, OSError):
        return ""


def ctrl(dev, name):
    m = re.search(rf"{name}:\s*(\d+)", _v4l2(dev, "-C", name))
    return int(m.group(1)) if m else None


def set_ctrl(dev, name, val):
    _v4l2(dev, "-c", f"{name}={val}")


def restore_defaults(dev):
    """把设备写回 app.py 那套控制项，返回没设成功的项名。

    体检会临时锁曝光做对照，中途异常时 auto_exposure 可能停在手动档。
    这里逐项写回，不依赖前面是否恢复成功，所以调用方放在 finally 里兜底。
    """
    failed = []
    for name, val in DEFAULT_CONTROLS.items():
        before = ctrl(dev, name)
        set_ctrl(dev, name, val)
        after = ctrl(dev, name)
        # 写不进去（只读项、设备已拔）不影响体检结论，但要能看见
        if after is not None and after != val:
            failed.append(f"{name}({before}→{after})")
    return failed


def _fourcc_text(v):
    return "".join(chr((int(v) >> s) & 0xFF) for s in (0, 8, 16, 24))


def _chk(key, name, level, lines, **facts):
    return {"key": key, "name": name, "level": level, "lines": lines, "facts": facts}


def _safe(key, name, thunk):
    """单项检测失败不该毁掉整份报告，降级成一条问题项。"""
    try:
        return thunk()
    except Exception as e:  # noqa: BLE001 - 硬件调用失败方式太多，统一兜住
        return _chk(key, name, "bad", [f"检测异常: {e!r}"])


def open_cap(dev, fps=TARGET_FPS):
    """按 app.py 的同一套参数开流：MJPG 1080p + 指定帧率。"""
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, int(fps))
    return cap


def sample(cap, seconds):
    """只 read，不做任何编码。返回帧率和帧间隔分布。"""
    for _ in range(5):  # 丢掉开流头几帧，曝光没稳
        cap.read()

    dts, fails = [], 0
    t_prev = time.time()
    t_end = t_prev + seconds
    while time.time() < t_end:
        ok, frame = cap.read()
        now = time.time()
        if not ok or frame is None:
            fails += 1
            time.sleep(0.01)
            continue
        dts.append(now - t_prev)
        t_prev = now

    if not dts:
        return {"fps": 0.0, "frames": 0, "fails": fails, "dur": seconds}

    d = sorted(dts)
    med = d[len(d) // 2]
    return {
        "fps": len(dts) / sum(dts),
        "frames": len(dts),
        "fails": fails,
        "dur": sum(dts),
        "dt_med_ms": med * 1000,
        "dt_p95_ms": d[min(len(d) - 1, int(len(d) * 0.95))] * 1000,
        "dt_max_ms": max(dts) * 1000,
        "stalls": sum(1 for x in dts if x > med * 1.5),
    }


# ---------------- 1. 设备与链路 ----------------
def _holders(dev):
    """谁在占着这个设备节点。fuser 不在就返回 None（表示查不了）。"""
    if not shutil.which("fuser"):
        return None
    try:
        r = subprocess.run(["fuser", dev], capture_output=True, text=True, timeout=5)
        return r.stdout.split() or []
    except (subprocess.SubprocessError, OSError):
        return None


def _usb_video_lines():
    """lsusb -t 里所有视频设备的行，行尾带着该设备的实际链路速率。"""
    if not shutil.which("lsusb"):
        return None
    try:
        r = subprocess.run(["lsusb", "-t"], capture_output=True, text=True, timeout=5)
    except (subprocess.SubprocessError, OSError):
        return None
    return [ln.strip() for ln in r.stdout.splitlines() if "Class=Video" in ln]


def check_link(dev):
    lines, level = [], "ok"
    if not os.path.exists(dev):
        return _chk("link", "设备与链路", "bad", [f"设备节点不存在: {dev}"])

    lines.append(f"节点 {dev} → {os.path.realpath(dev)}")

    busy = _holders(dev)
    if busy is None:
        lines.append("占用情况: 查不到（无 fuser）")
    elif busy:
        lines.append("被占用，进程: " + ", ".join(busy))
        level = "warn"
    else:
        lines.append("无其他进程占用")

    vids = _usb_video_lines()
    if vids is None:
        lines.append("USB 链路: 查不到（无 lsusb）")
    elif not vids:
        lines.append("USB 链路: lsusb -t 里没有 Class=Video，确认相机是否走 USB")
        level = "warn"
    else:
        for ln in vids:
            lines.append(f"USB {ln}")
            # 12M/1.5M 是 USB 全速/低速，1080p MJPG 不可能跑起来
            if re.search(r"\b(12M|1\.5M)\b", ln):
                level = "bad"
                lines.append("↑ 全速链路，带宽远远不够 1080p")

    return _chk("link", "设备与链路", level, lines)


# ---------------- 2. 能力档位 ----------------
def parse_formats(text):
    """解析 --list-formats-ext，返回 {fmt: {size: [fps, ...]}}。"""
    out, fmt, size = {}, None, None
    for raw in text.splitlines():
        s = raw.strip()
        m = re.match(r"\[\d+\]: '(\w+)'", s)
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


def check_formats(dev):
    table = parse_formats(_v4l2(dev, "--list-formats-ext"))
    if not table:
        return _chk(
            "fmt", "能力档位", "warn", ["读不到格式档位表，v4l2-ctl 是否可用？"]
        )

    lines = ["支持格式: " + "、".join(table)]
    sizes = table.get("MJPG", {})
    if not sizes:
        return _chk(
            "fmt",
            "能力档位",
            "bad",
            lines + ["没有 MJPG 格式，1080p 只能走未压缩，USB 送不动"],
        )

    for sz, fps in sorted(sizes.items()):
        lines.append(f"MJPG {sz}: " + "、".join(f"{f:g}" for f in sorted(fps)) + " fps")

    got = sizes.get("1920x1080")
    if not got:
        onesi = [sz for sz in sizes if sz.startswith("1920x")]
        level = "bad"
        lines.append(f"1920x1080 不在档位表里，1920 宽只有: {onesi or '无'}")
    elif any(abs(f - TARGET_FPS) < 1 for f in got):
        level = "ok"
    else:
        level = "warn"
        lines.append(
            f"↑ 硬件最高 {max(got):g}fps，到不了 {TARGET_FPS:g}，软件再怎么改也没用"
        )

    return _chk("fmt", "能力档位", level, lines)


# ---------------- 3. 格式协商回读 ----------------
def check_negotiation(dev, cap):
    """set 完必须读回来：设备到底接受了什么，只能问它自己。"""
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    code = _fourcc_text(int(cap.get(cv2.CAP_PROP_FOURCC)))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    lines = [f"实际生效: {w}x{h} {code} @ {fps:g}fps"]
    problems = []
    if (w, h) != (1920, 1080):
        problems.append(f"分辨率被降为 {w}x{h}")
    if code != "MJPG":
        problems.append(f"格式不是 MJPG（{code}）")
    if fps < TARGET_FPS - 1:
        problems.append(f"帧率协商到 {fps:g}，不是 {TARGET_FPS:g}")

    if problems:
        lines.append(
            f"请求 1920x1080 MJPG {TARGET_FPS:g}fps，但 " + "；".join(problems)
        )
        level = "bad"
    else:
        level = "ok"

    # 驱动侧的帧率上报不是承诺，只是协商结果，真正的出帧率看下一项
    lines.append("注意：这里只是协商值，真实出帧率以下一项裸读为准")
    return _chk("neg", "格式协商回读", level, lines)


# ---------------- 4. 裸读帧率 ----------------
def check_fps_raw(s):
    if not s["frames"]:
        return _chk("fps", "裸读帧率", "bad", ["读不到任何帧"])

    level = "ok" if s["fps"] >= FPS_OK else ("warn" if s["fps"] >= FPS_WARN else "bad")
    lines = [
        f"{s['frames']} 帧 / {s['dur']:.2f}s → {s['fps']:.1f} fps",
        "帧间隔 中位 {:.1f} / p95 {:.1f} / 最大 {:.1f} ms".format(
            s["dt_med_ms"], s["dt_p95_ms"], s["dt_max_ms"]
        ),
        f"停顿（间隔 > 1.5×中位）{s['stalls']} 次，读失败 {s['fails']} 次",
    ]
    return _chk("fps", "裸读帧率", level, lines, fps_raw=s["fps"])


# ---------------- 5. 曝光对照 ----------------
def check_exposure(dev, auto, exp, base, locked):
    """自动曝光下的帧率 vs 锁 16.6ms 后的帧率，差值就是曝光拖累的量。"""
    lines = [f"auto_exposure={auto}，exposure_time_absolute={exp}（单位 100µs）"]
    # 自动曝光下这个控制量是上次生效值或残留值，跟当下出帧率可以完全矛盾
    # （比如报 204ms 却还在出 25fps），所以只在手动曝光时才拿它做硬判断。
    manual = auto == 1
    if exp is None:
        lines.append("读不到曝光时长")
    elif manual:
        need = 1_000_000 / TARGET_FPS  # 目标帧率允许的最长曝光，微秒
        lines.append(
            f"手动曝光 {exp * 100}µs，{TARGET_FPS:g}fps 的理论上限是 {need:.0f}µs"
        )
        if exp * 100 > need:
            lines.append(f"↑ 曝光本身已经超过帧周期，硬到不了 {TARGET_FPS:g}fps")
    else:
        lines.append(f"自动曝光下读到 {exp * 100}µs，该值不可信，以对照实验为准")

    if locked is None:
        lines.append("曝光已锁定或不可调，跳过对照")
        return _chk("exp", "曝光与帧率", "skip", lines)

    lines.append(
        f"对照：自动曝光 {base['fps']:.1f}fps → 锁 16.6ms {locked['fps']:.1f}fps"
        f"（提升 {locked['fps'] - base['fps']:+.1f}）"
    )
    if base["fps"] < FPS_OK and locked["fps"] >= FPS_OK:
        level = "bad"  # 结论重要，标成问题项，别让它淹没在 warn 里
        lines.append("↑ 掉帧是自动曝光拉长曝光造成的")
    elif locked["fps"] < FPS_OK:
        level = "warn"
        lines.append("↑ 锁曝光也上不去，瓶颈不在曝光")
    else:
        level = "ok"

    return _chk("exp", "曝光与帧率", level, lines, fps_locked=locked["fps"], auto=auto)


# ---------------- 6. 处理开销拆解 ----------------
def check_cost(cap, base_fps):
    """预览每帧的串行开销（缩 720p + JPEG 编码），和相机帧周期比。

    录制已经改成 ffmpeg 直采，Python 循环里只剩预览这一条重活，
    所以这里只量预览。旧路径的 cv2.VideoWriter（1080p MJPG 275ms/帧）
    已经不在链路上，计入它会把结论带偏成"录制吃不满帧率"。
    """
    ok, frame = cap.read()
    if not ok or frame is None:
        return _chk("cost", "处理开销拆解", "skip", ["取不到帧，跳过"])

    t_resize, t_jpeg = [], []
    for _ in range(COST_ROUNDS):
        t = time.time()
        small = cv2.resize(frame, (1280, 720))
        t_resize.append(time.time() - t)
        t = time.time()
        cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        t_jpeg.append(time.time() - t)

    avg = lambda xs: sum(xs) / len(xs) * 1000  # noqa: E731 - 只是就地取均值
    ms_resize, ms_jpeg = avg(t_resize), avg(t_jpeg)

    # 只算处理耗时，不含等帧：read 的阻塞时间就是相机自己的帧周期，
    # 加进去等于把相机的时间记到我们头上，必然误判成"处理太慢"。
    proc_ms = ms_resize + ms_jpeg
    ub = 1000 / proc_ms if proc_ms else 0
    frame_ms = 1000 / base_fps if base_fps else 0
    ratio = proc_ms / frame_ms if frame_ms else 0

    lines = [
        f"预览单帧：缩 720p {ms_resize:.1f} + JPEG q80 {ms_jpeg:.1f} = {proc_ms:.1f} ms",
        f"相机帧周期 {frame_ms:.1f} ms（{base_fps:.1f} fps），只跑预览的上限 {ub:.0f} fps",
    ]
    if ratio > 1:
        level = "bad"
        lines.append(
            f"↑ 预览比帧周期还长（占 {ratio * 100:.0f}%），开着预览就吃不满相机帧率"
        )
    elif ratio > 0.7:
        level = "warn"
        lines.append(
            f"↑ 预览占了帧周期的 {ratio * 100:.0f}%，余量不多，预览开着时可能掉帧"
        )
    else:
        level = "ok"
        lines.append(f"↑ 预览占帧周期 {ratio * 100:.0f}%，余量够")
    lines.append("说明：录制走 ffmpeg 直采，不经过这段处理，所以这项只影响预览画面")
    return _chk(
        "cost",
        "处理开销拆解",
        level,
        lines,
        preview_ms=proc_ms,
        preview_ub=ub,
        preview_ratio=ratio,
    )


# ---------------- 7. 双相机并发 ----------------
def check_concurrent(primary, other):
    """先测后路单独跑，再测两路同开。

    少了第一段，两路同开时后路读不到帧就只有一种解释"设备坏了"，
    而实际上绝大多数是 USB2 带宽互挤 —— 单路明明好好的。
    """
    if not other:
        return _chk("conc", "双相机并发", "skip", ["另一路相机没配置，跳过"])
    if not os.path.exists(other):
        return _chk("conc", "双相机并发", "skip", [f"另一路节点不存在: {other}"])

    # 第一段：后路自己关起门来跑
    solo_cap = open_cap(other)
    if solo_cap is None:
        return _chk(
            "conc",
            "双相机并发",
            "bad",
            ["后路单独都打不开：设备被别的进程占着，或节点根本不是出图的那个"],
            conc_solo=0.0,
            conc_dead="后路",
        )
    solo = sample(solo_cap, SOLO_SEC)
    solo_cap.release()
    solo_fps = solo["fps"]

    if not solo["frames"]:
        return _chk(
            "conc",
            "双相机并发",
            "bad",
            [
                "后路单独开也一帧读不到",
                "↑ 这跟并发无关，是这路相机自己没出流：查线、换 USB 口、确认节点",
            ],
            conc_solo=0.0,
            conc_dead="后路",
        )

    # 第二段：两路同时开，和单路基线比
    caps, out = {}, {}

    def run(key, dev):
        cap = open_cap(dev)
        if cap is None:
            out[key] = None
            return
        caps[key] = cap
        out[key] = sample(cap, CONC_SEC)

    ts = [
        threading.Thread(target=run, args=("a", primary)),
        threading.Thread(target=run, args=("b", other)),
    ]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for cap in caps.values():
        cap.release()

    a, b = out.get("a"), out.get("b")
    if not a or not b:
        who = "后路" if a else "前路"
        return _chk(
            "conc",
            "双相机并发",
            "warn",
            [
                f"{who}单独能跑 {solo_fps:.1f}fps，两路同开却打不开了 —— 带宽被另一路占满"
            ],
            conc_solo=solo_fps,
            conc_dead=who,
        )

    lines = [
        f"后路单独 {solo_fps:.1f} fps",
        f"两路同开：前路 {a['fps']:.1f} fps，后路 {b['fps']:.1f} fps",
    ]
    dead = [n for n, s in (("前路", a), ("后路", b)) if not s["frames"]]
    if dead:
        # 单路证明过能跑，所以这里的成因一定是互挤，不是设备故障
        lines.append(
            f"↑ {'、'.join(dead)}两路同开时读到 0 帧，单独跑却有 {solo_fps:.1f}fps"
            " —— USB2 带宽互挤，不是相机坏了"
        )
        lines.append(
            "说明：调试台和部署都是单路切换使用，同一时刻只开一路，不受这项影响"
        )
        return _chk(
            "conc",
            "双相机并发",
            "warn",
            lines,
            conc_solo=solo_fps,
            conc_dead="、".join(dead),
        )

    pair = min(a["fps"], b["fps"])
    level = "ok" if pair >= FPS_OK else "warn"
    if level == "warn":
        lines.append(
            f"↑ 单路能跑 {solo_fps:.1f}fps，两路同开只剩 {pair:.1f}fps"
            " —— USB 带宽或 CPU 不够同时跑两路"
        )
    return _chk(
        "conc",
        "双相机并发",
        level,
        lines,
        conc_solo=solo_fps,
        conc_a=a["fps"],
        conc_b=b["fps"],
        conc_pair=pair,
    )


# ---------------- 8. 录制时间轴 ----------------
def _probe(path):
    if not shutil.which("ffprobe"):
        return {}
    try:
        r = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=r_frame_rate,nb_read_frames,duration:format=duration",
                "-of",
                "json",
                path,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        s = json.loads(r.stdout)
        st = s["streams"][0]
        num, den = st["r_frame_rate"].split("/")
        # AVI 的流时长经常是空的，退到容器时长
        dur = st.get("duration") or s.get("format", {}).get("duration") or 0
        return {
            "declared_fps": float(num) / float(den),
            "frames": int(st.get("nb_read_frames") or 0),
            "duration": float(dur),
        }
    except (subprocess.SubprocessError, OSError, ValueError, KeyError, IndexError):
        return {}


def check_timeline(dev, size=(1920, 1080), fps=TARGET_FPS, raw_fps=None):
    """走 app.py 真正用的录制路径录几秒，验两件事：

    1. 文件内帧率是否等于相机出帧率 —— 这个才决定回放速度；
    2. 开流前空档有多长 —— ffmpeg 打开设备、协商格式、分配缓冲这段
       没有帧进文件，却计在墙钟里，所以「文件时长 < 墙钟」是正常的，
       不能当成时间轴压缩。
    """
    rec = Recorder()
    path = os.path.join(tempfile.mkdtemp(), "doctor.avi")
    ok, msg = rec.start(dev, path, size, fps)
    if not ok:
        return _chk("rec", "录制时间轴", "bad", [f"录制起不来: {msg}"])

    time.sleep(REC_SEC)
    ok, info = rec.stop()
    if not ok:
        return _chk("rec", "录制时间轴", "bad", [f"录制没正常收尾: {info}"])

    wall = info  # Recorder 自己计的墙钟时长，从 ffmpeg 起步那一刻算
    probe = _probe(path)
    shutil.rmtree(os.path.dirname(path), ignore_errors=True)

    if not probe:
        return _chk(
            "rec",
            "录制时间轴",
            "warn",
            [f"录了 {wall:.1f}s，但 ffprobe 读不出文件信息（没装 ffprobe？）"],
        )

    dur = probe["duration"]
    frames = probe["frames"]
    if not dur or not wall:
        return _chk("rec", "录制时间轴", "warn", ["文件时长或墙钟时长读不到"])

    file_fps = frames / dur if dur else 0
    startup = max(0.0, wall - dur)

    lines = [
        f"录 {wall:.1f}s → 文件 {dur:.2f}s，{frames} 帧（{file_fps:.1f} fps）",
        f"开流开销 {startup:.1f}s：ffmpeg 打开设备到出第一帧的时间，这段没有画面",
    ]

    drift = None
    if raw_fps:
        drift = (file_fps - raw_fps) / raw_fps
        lines.append(
            f"对照相机实测 {raw_fps:.1f} fps，文件内 {file_fps:.1f} fps"
            f"（偏差 {drift * 100:+.0f}%）"
        )
        if abs(drift) <= 0.05:
            level = "ok"
            lines.append("↑ 帧间隔和相机一致，回放速度是对的")
        else:
            level = "warn" if abs(drift) <= 0.2 else "bad"
            lines.append(f"↑ 回放会以 {1 + drift:.2f} 倍速播放，时间轴真的失真")
    else:
        level = "warn"
        lines.append("↑ 缺相机基线帧率，只能报数字，判断不了回放速度")

    if startup > 1.0:
        level = "warn" if level == "ok" else level
        lines.append(
            f"↑ 开流要 {startup:.1f}s，偏慢，开头这段画面会丢，值得查设备探测耗时"
        )

    return _chk(
        "rec",
        "录制时间轴",
        level,
        lines,
        rec_dur=dur,
        rec_wall=wall,
        rec_frames=frames,
        rec_file_fps=file_fps,
        rec_raw_fps=raw_fps,
        rec_drift=drift,
        rec_startup=startup,
    )


# ---------------- 汇总 ----------------
def _verdict(checks):
    facts = {}
    for c in checks:
        facts.update(c.get("facts") or {})
    raw = facts.get("fps_raw")
    locked = facts.get("fps_locked")
    prev_ratio = facts.get("preview_ratio")

    v = []
    if raw is not None and raw < FPS_OK:
        v.append(f"相机实际只给 {raw:.1f}fps，达不到 {TARGET_FPS:g}fps。")
        if locked is not None and locked >= FPS_OK:
            v.append(
                f"锁 16.6ms 曝光后回到 {locked:.1f}fps —— 掉帧是自动曝光拉长曝光造成的。"
            )
        elif locked is not None:
            v.append(f"锁 16.6ms 曝光也只有 {locked:.1f}fps —— 瓶颈不在曝光。")
    # 相机没出流是硬件层面的故障，藏在明细里就会被忽略，必须进结论
    dead = facts.get("conc_dead")
    solo = facts.get("conc_solo")
    if dead and solo:
        v.append(
            f"两路同开时{dead}读到 0 帧，单独跑却有 {solo:.1f}fps —— USB2 带宽互挤，"
            "单路使用不受影响。"
        )
    elif dead:
        v.append(
            f"{dead}单独打开也一帧读不到 —— 查线、USB 口，或确认节点是不是出图的那个。"
        )
    pair = facts.get("conc_pair")
    if pair is not None and pair < FPS_OK:
        v.append(
            f"两路同开各只剩 {pair:.1f}fps（单路 {solo:.1f}fps）—— 带宽或 CPU 不够同时跑两路。"
        )
    # 预览的耗时只影响画面流畅度，录制不经过它，不能混在一起说
    if prev_ratio is not None and prev_ratio > 0.7:
        v.append(
            f"预览每帧 {facts['preview_ms']:.0f}ms，占相机帧周期 {prev_ratio * 100:.0f}%"
            f" —— 开着预览会掉帧（不影响录制）。"
        )
    drift = facts.get("rec_drift")
    if drift is not None and abs(drift) > 0.05:
        v.append(
            f"文件内 {facts['rec_file_fps']:.1f}fps vs 相机 {facts['rec_raw_fps']:.1f}fps"
            f"（{drift * 100:+.0f}%）—— 回放速度会跟着错。"
        )
    startup = facts.get("rec_startup")
    if startup is not None and startup > 1.0:
        v.append(f"录制开流前有 {startup:.1f}s 空档，开头这段没进文件。")
    bad_restore = facts.get("restore_failed")
    if bad_restore:
        v.append(f"有 {bad_restore} 项相机参数没写回默认值，看明细里是哪几个。")
    if not v:
        # 没拿到任何数据时不能默认说"正常"：设备打不开就没有 facts，那是最糟的情况
        failed = [c["name"] for c in checks if c["level"] == "bad"]
        if failed:
            v.append("这些项没跑通，先看明细：" + "、".join(failed))
        else:
            v.append("各项指标正常，没找到明显瓶颈。")
    return v


def run(primary, other=None):
    """跑完全部检测。primary 必填，other 是另一路相机（没有就跳过并发项）。"""
    t0 = time.time()
    checks = [
        _safe("link", "设备与链路", lambda: check_link(primary)),
        _safe("fmt", "能力档位", lambda: check_formats(primary)),
    ]

    cap = open_cap(primary)
    if cap is None:
        checks.append(
            _chk("neg", "格式协商回读", "bad", ["设备打不开，后续检测全部跳过"])
        )
        return _report(primary, checks, t0)

    try:
        checks.append(
            _safe("neg", "格式协商回读", lambda: check_negotiation(primary, cap))
        )

        auto = ctrl(primary, "auto_exposure")
        exp = ctrl(primary, "exposure_time_absolute")
        base = sample(cap, SAMPLE_SEC)
        checks.append(_safe("fps", "裸读帧率", lambda: check_fps_raw(base)))

        # 曝光对照：临时锁 2 秒看帧率，无论成败都要回到自动曝光，
        # 否则设备会停在手动档、画面定在某个亮度上。
        locked = None
        if auto is not None and auto != 1:
            try:
                set_ctrl(primary, "auto_exposure", 1)
                set_ctrl(primary, "exposure_time_absolute", LOCKED_EXPOSURE)
                locked = sample(cap, LOCKED_SEC)
            finally:
                set_ctrl(primary, "auto_exposure", auto)
                if exp is not None:
                    set_ctrl(primary, "exposure_time_absolute", exp)
        checks.append(
            _safe(
                "exp",
                "曝光与帧率",
                lambda: check_exposure(primary, auto, exp, base, locked),
            )
        )
        checks.append(
            _safe("cost", "处理开销拆解", lambda: check_cost(cap, base["fps"]))
        )
    finally:
        cap.release()

    checks.append(_safe("conc", "双相机并发", lambda: check_concurrent(primary, other)))
    # 传入裸读帧率当下限基线：文件内帧率该和它一致，和墙钟时长比没有意义
    checks.append(
        _safe("rec", "录制时间轴", lambda: check_timeline(primary, raw_fps=base["fps"]))
    )
    checks.append(_safe("restore", "参数恢复", lambda: check_restore(primary)))

    return _report(primary, checks, t0)


def check_restore(dev):
    """体检前后相机状态要一致：把 app.py 那套控制项写回去并复核。

    这段单独成为一项，是因为"体检会不会改坏我的相机设置"必须能看见答案，
    而不是靠"代码里应该有恢复"来相信。
    """
    failed = restore_defaults(dev)
    if failed:
        return _chk(
            "restore",
            "参数恢复",
            "warn",
            [
                "这些项没写回默认值: " + "、".join(failed),
                "↑ 手动 v4l2-ctl 设一次，或重插相机",
            ],
            restore_failed=len(failed),
        )
    return _chk(
        "restore",
        "参数恢复",
        "ok",
        [
            f"已写回 {len(DEFAULT_CONTROLS)} 项，自动曝光 auto_exposure={DEFAULT_CONTROLS['auto_exposure']}",
            "体检不留下状态：格式和帧率每次 open 都会重设，控制项由这一步复原",
        ],
    )


def _report(dev, checks, t0):
    return {
        "device": dev,
        "elapsed": round(time.time() - t0, 1),
        "checks": checks,
        "verdict": _verdict(checks),
    }
