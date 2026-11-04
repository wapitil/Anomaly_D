"""曝光扫描：换不同曝光/增益各拍几帧，报直方图统计，帮你挑参数。

用法（在板子上跑）：
    python3 exposure_scan.py                       # 默认扫 2/5/10ms，gain 固定 100
    python3 exposure_scan.py -d /dev/video0        # 指定设备
    python3 exposure_scan.py --exposures 10,20,50  # 自定义曝光（单位 100µs）
    python3 exposure_scan.py --gains 64,100,128    # 每档曝光 × 每档增益都拍一遍

每档保存一张 JPEG（exposure_scan_out/ 目录），结束时把相机参数恢复成进来的样子。
看输出时挑：均值落在 90~150、过曝像素（>=250）占比接近 0 的那档。
"""

import argparse
import os
import re
import subprocess
import sys
import time

import cv2
import numpy as np

# ---------------- v4l2 小工具（与 camera_doctor 同一套写法） ----------------

def _v4l2(dev, *args, timeout=8):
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
    m = re.search(rf"{name}:\s*(-?\d+)", _v4l2(dev, "-C", name))
    return int(m.group(1)) if m else None


def set_ctrl(dev, name, val):
    _v4l2(dev, "-c", f"{name}={val}")


def ctrl_ranges(dev):
    """解析 --list-ctrls，返回 {控件名: (min, max, step)}，读不到为 None。"""
    out = {}
    for line in _v4l2(dev, "--list-ctrls").splitlines():
        m = re.match(r"\s*(\w+)\s+0x[0-9a-fA-F]+\s+\(\w+\)\s*:\s*(.*)$", line)
        if not m:
            continue
        name, tail = m.group(1), m.group(2)

        def num(key):
            mm = re.search(rf"{key}=(-?\d+)", tail)
            return int(mm.group(1)) if mm else None

        out[name] = (num("min"), num("max"), num("step"))
    return out


def clamp(dev, ranges, name, val):
    lo, hi, step = ranges.get(name, (None, None, None))
    if lo is None or hi is None:
        return val
    v = max(lo, min(hi, val))
    if step and step > 1:
        v = lo + ((v - lo) // step) * step
    return int(v)


# ---------------- 拍帧与统计 ----------------

SKIP_FRAMES = 10   # 改完曝光先丢这么多帧，让 ISP/驱动稳定
KEEP_FRAMES = 5    # 取这么多帧做平均统计


def grab_stats(dev, exp100us, gain, out_dir):
    """按给定曝光+增益抓帧，返回统计 dict；失败返回 None。"""
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        return None
    try:
        for _ in range(SKIP_FRAMES):
            cap.read()
        frames = []
        for _ in range(KEEP_FRAMES):
            ok, frame = cap.read()
            if not ok:
                return None
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()

    gray = np.mean(np.stack(frames), axis=0).astype(np.uint8)
    hist = np.bincount(gray.ravel(), minlength=256)
    total = gray.size
    stats = {
        "mean": float(gray.mean()),
        "median": int(np.median(gray)),
        "p99": int(np.percentile(gray, 99)),
        "clip_pct": 100.0 * hist[250:].sum() / total,  # 过曝像素占比
        "dark_pct": 100.0 * hist[:10].sum() / total,   # 死黑像素占比
    }
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"exp{exp100us:04d}_gain{gain:03d}.jpg")
    cv2.imwrite(path, frames[-1])
    stats["file"] = path
    return stats


def main():
    ap = argparse.ArgumentParser(description="扫描曝光/增益并输出亮度统计")
    ap.add_argument("-d", "--device", default="/dev/video0")
    ap.add_argument("--exposures", default="20,50,100",
                    help="逗号分隔，单位 100µs（20=2ms, 50=5ms, 100=10ms）")
    ap.add_argument("--gains", default="100", help="逗号分隔，每档曝光逐个搭配")
    ap.add_argument("--out", default="exposure_scan_out", help="JPEG 输出目录")
    args = ap.parse_args()

    dev = args.device
    ranges = ctrl_ranges(dev)
    if not ranges:
        print("警告：读不到控件量程（v4l2-ctl 不可用？），值将原样写入", file=sys.stderr)

    # 记下当前值，结束时恢复
    saved = {n: ctrl(dev, n)
             for n in ("auto_exposure", "exposure_time_absolute", "gain")}

    exps = [int(x) for x in args.exposures.split(",")]
    gains = [int(x) for x in args.gains.split(",")]

    print(f"{'exp(100µs)':>10} {'ms':>5} {'gain':>5} {'mean':>6} {'median':>7} "
          f"{'p99':>4} {'clip%':>6} {'dark%':>6}  file")
    results = []
    for exp in exps:
        for gain in gains:
            # 先切手动，曝光才写得进去
            set_ctrl(dev, "auto_exposure", 1)
            set_ctrl(dev, "exposure_time_absolute",
                     clamp(dev, ranges, "exposure_time_absolute", exp))
            set_ctrl(dev, "gain", clamp(dev, ranges, "gain", gain))
            time.sleep(0.2)
            s = grab_stats(dev, exp, gain, args.out)
            if s is None:
                print(f"{exp:>10} {exp/10:>5} {gain:>5}  拍帧失败，跳过")
                continue
            results.append((exp, gain, s))
            print(f"{exp:>10} {exp/10:>5.1f} {gain:>5} {s['mean']:>6.1f} "
                  f"{s['median']:>7} {s['p99']:>4} {s['clip_pct']:>6.2f} "
                  f"{s['dark_pct']:>6.2f}  {s['file']}")

    # 恢复原参数
    for name, val in saved.items():
        if val is not None:
            set_ctrl(dev, name, val)
    print("\n相机参数已恢复原值。")

    ok = [r for r in results if r[2]["clip_pct"] < 0.5 and 90 <= r[2]["mean"] <= 150]
    if ok:
        best = min(ok, key=lambda r: r[2]["clip_pct"])
        print(f"建议：exp={best[0]}（{best[0]/10:.1f}ms）gain={best[1]}，"
              f"mean={best[2]['mean']:.1f}，过曝 {best[2]['clip_pct']:.2f}%")
    elif results:
        print("没有一档同时满足『均值 90~150 且过曝 <0.5%』——"
              "全暗就加大增益，全曝就加 ND/调灯，或把量程上下限发我看看。")


if __name__ == "__main__":
    main()
