"""正常样本一条龙：选视频 → 抽帧 → 挑图 → 建 normal bank（板端网页工具）。

跑法:
    python3 tools/curate_app.py

视频目录不钉在启动参数里：页面顶部有路径栏，可以直接输入、点上一级、点子目录进去。
--video-dir 只决定“启动时打开哪个”，不给就沿用上次页面上用过的目录，
再没有才回到仓库根的 video/（tools/app.py 录制就落在这里）。

浏览器打开 http://<板子IP>:8010/ ，三个页面一步接一步：
    1. 选视频、定抽帧间隔 → 后台抽原图 + 去重 + 算指标
    2. 逐帧看原图、X 剔除、S 保存 → kept.json
    3. 建库 → 复用 vision.learn.build_bank，产出 models/cur_feat.npz

这个文件只做编排和界面：抽帧是视频特有的入口（生产走相机），建库/提特征/
阈值校准全部调 vision/ 下的生产代码，一行不复制。
"""

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.vision.learn import build_bank
from pipeline.vision.model import DEFAULT_MODEL_PATH

logger = logging.getLogger("curate_app")

app = Flask(__name__, template_folder=str(TOOLS_DIR / "templates"))

BATCH_ROOT = REPO_ROOT / "data" / "HB_APP"
VIDEO_DIR = REPO_ROOT / "video"
BANK_PATH = REPO_ROOT / "models" / "cur_feat.npz"
LAST_DIR_FILE = None  # 启动时按 --batch-root 定位，用来记住页面上选过的目录

# 建库用的 BPU 模型：默认是生产那个 320 的，页面上可以换成别的 .bin（比如以后 640 的）
MODEL_PATH = DEFAULT_MODEL_PATH
MODEL_DIR = DEFAULT_MODEL_PATH.parent
LAST_MODEL_FILE = None

VIDEO_SUFFIX = {".mp4", ".avi", ".mkv", ".mov", ".ts", ".mjpg", ".m4v"}

# 建库参数固定成生产默认值：页面上能调参，就会调出一个只有本机好看的数字。
CORESET_RATIO = 0.10
THRESHOLD_SCALE = 1.10

JOB_LOCK = threading.Lock()
JOB_THREAD = None  # 当前后台线程，用来判断"任务在跑"还是"线程死了槽位没收尾"
JOB = {
    "kind": None,
    "stage": "idle",
    "done": 0,
    "total": 0,
    "note": "",
    "started": None,
    "finished": True,
    "error": None,
    "result": None,
    "batch": None,
    "stop": False,
}


# ---------------------------------------------------------------------------
# 批次与文件
# ---------------------------------------------------------------------------


def safe_batch(name):
    """批次名必须是 BATCH_ROOT 的直接子目录，挡住 ../ 之类的路径穿越。"""
    if not name:
        abort(400, "缺少 batch 参数")
    root = BATCH_ROOT.resolve()
    target = (root / name).resolve()
    if target.parent != root:
        abort(404, "非法批次名")
    if not (target / "index.json").is_file():
        abort(404, f"批次不存在或缺少 index.json: {name}")
    return target


def batch_file(batch_dir, kind, name):
    base = (batch_dir / kind).resolve()
    target = (base / name).resolve()
    if base not in target.parents or not target.is_file():
        abort(404, "文件不存在")
    return target


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def unique_batch(stem):
    """批次名默认用视频文件名；重名就加时间戳，绝不覆盖已有批次。"""
    base = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", stem) or "batch"
    if not (BATCH_ROOT / base).exists():
        return base
    stamped = f"{base}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return stamped if not (BATCH_ROOT / stamped).exists() else f"{stamped}_2"


def bank_info():
    """当前生效 bank 的只读信息，页面上显示"现在用的是哪个库"。"""
    if not BANK_PATH.is_file():
        return {"exists": False}
    info = {
        "exists": True,
        "path": str(BANK_PATH),
        "mtime": datetime.fromtimestamp(BANK_PATH.stat().st_mtime).strftime(
            "%Y-%m-%d %H:%M"
        ),
        "size_mb": round(BANK_PATH.stat().st_size / 1024 / 1024, 1),
    }
    try:
        with np.load(BANK_PATH) as saved:
            info["memory"] = int(saved["normal_features"].shape[0])
            info["threshold"] = float(saved["threshold"])
    except (OSError, KeyError, ValueError):
        pass
    return info


def model_info():
    """当前建库用的 .bin，以及 models/ 下还有哪些可换。"""
    path = Path(MODEL_PATH)
    info = {
        "current": str(path),
        "name": path.name,
        "dir": str(MODEL_DIR),
        "exists": path.is_file(),
        "models": [],
    }
    if not info["exists"]:
        info["error"] = f"模型文件不存在: {path}"

    entries = []
    seen = set()
    try:
        candidates = sorted(MODEL_DIR.glob("*.bin"))
    except OSError:
        candidates = []
    for item in candidates:
        try:
            stat = item.stat()
        except OSError:
            continue
        entries.append(
            {
                "name": item.name,
                "path": str(item),
                "size_mb": round(stat.st_size / 1024 / 1024, 1),
                "mtime": datetime.fromtimestamp(stat.st_mtime).strftime("%m-%d %H:%M"),
            }
        )
        seen.add(item.name)

    # 当前模型放在别的目录（--model 指过去的）时，也让它出现在列表里
    if path.is_file() and path.name not in seen:
        stat = path.stat()
        entries.insert(
            0,
            {
                "name": path.name,
                "path": str(path),
                "size_mb": round(stat.st_size / 1024 / 1024, 1),
                "mtime": datetime.fromtimestamp(stat.st_mtime).strftime("%m-%d %H:%M"),
            },
        )
    info["models"] = entries
    return info


def remember_model(path):
    if LAST_MODEL_FILE is None:
        return
    try:
        Path(LAST_MODEL_FILE).write_text(json.dumps(str(path)), encoding="utf-8")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# 后台任务：同一时刻只允许一个（BPU 提取器是单例子进程）
# ---------------------------------------------------------------------------


def job_start(kind, batch=None, total=0, note=""):
    global JOB_THREAD
    with JOB_LOCK:
        if not JOB["finished"]:
            alive = JOB_THREAD is not None and JOB_THREAD.is_alive()
            if alive:
                return False
            # 线程已经死了却没收尾（旧版本崩溃、异常逃出 try 等）：
            # 把槽位收回来，别让"已有任务在跑"卡死所有人
            logger.warning("上一个任务线程已退出但未收尾，回收任务槽位")
            JOB["finished"] = True
        JOB.update(
            kind=kind,
            stage="running",
            done=0,
            total=total,
            note=note,
            started=time.time(),
            finished=False,
            error=None,
            result=None,
            batch=batch,
            stop=False,
        )
        return True


def job_update(done=None, total=None, note=None, stage=None):
    with JOB_LOCK:
        if done is not None:
            JOB["done"] = done
        if total is not None:
            JOB["total"] = total
        if note is not None:
            JOB["note"] = note
        if stage is not None:
            JOB["stage"] = stage


def job_finish(error=None, result=None):
    with JOB_LOCK:
        JOB["finished"] = True
        JOB["error"] = error
        JOB["result"] = result
        JOB["stage"] = "error" if error else "done"


def job_snapshot():
    with JOB_LOCK:
        snapshot = dict(JOB)
    snapshot["elapsed"] = (
        round(time.time() - snapshot["started"], 1) if snapshot["started"] else 0
    )
    return snapshot


def job_stopping():
    with JOB_LOCK:
        return JOB["stop"]


def spawn_job(target, *args):
    """启动后台任务线程并登记，job_start 靠它判断槽位是否真的被占用。"""
    global JOB_THREAD
    thread = threading.Thread(target=target, args=args, daemon=True)
    JOB_THREAD = thread
    thread.start()


# ---------------------------------------------------------------------------
# 抽帧：视频 → 原图 + 缩略图 + 指标（生产走相机，这段是视频特有的入口）
# ---------------------------------------------------------------------------


def frame_metrics(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()), float(cv2.Laplacian(gray, cv2.CV_64F).var())


def signature(image):
    """64x36 灰度指纹，只用来判断相邻帧是否几乎相同（车停着/慢速时成段重复）。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype("int16")


def extract_thread(video_path, interval, diff, limit, quality, batch):
    batch_dir = BATCH_ROOT / batch
    original_dir = batch_dir / "original"
    thumb_dir = batch_dir / "thumbs"
    records = []
    try:
        original_dir.mkdir(parents=True, exist_ok=True)
        thumb_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"视频打开失败: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, round(fps * interval))
        job_update(total=total_frames, note=f"解码 {video_path.name}（{fps:.0f}fps）")

        previous = None
        skipped_diff = 0
        index = 0
        try:
            while True:
                if job_stopping():
                    job_update(note="已停止")
                    break
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if index % step:
                    index += 1
                    continue
                index += 1

                current = signature(frame)
                if previous is not None and diff > 0:
                    if float(abs(current - previous).mean()) < diff:
                        skipped_diff += 1
                        job_update(done=index)
                        continue
                previous = current

                height, width = frame.shape[:2]
                name = f"{len(records):06d}.jpg"
                if not cv2.imwrite(
                    str(original_dir / name),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, quality],
                ):
                    raise RuntimeError(f"原图保存失败: {name}")

                thumb = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
                cv2.imwrite(
                    str(thumb_dir / name), thumb, [cv2.IMWRITE_JPEG_QUALITY, 80]
                )

                mean, sharpness = frame_metrics(frame)
                records.append(
                    {
                        "file": name,
                        "frame": index - 1,
                        "seconds": round((index - 1) / fps, 3),
                        "width": width,
                        "height": height,
                        "mean": round(mean, 2),
                        "sharpness": round(sharpness, 2),
                    }
                )
                job_update(
                    done=index,
                    note=f"已存 {len(records)} 帧（跳过重复 {skipped_diff}）",
                )
                if limit and len(records) >= limit:
                    break
        finally:
            cap.release()

        if len(records) < 2:
            raise RuntimeError(f"只抽到 {len(records)} 帧，样本不够建库")

        (batch_dir / "index.json").write_text(
            json.dumps(
                {
                    "batch": batch,
                    "video": str(video_path),
                    "interval": interval,
                    "diff": diff,
                    "fps": round(fps, 3),
                    "frames": records,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        size_mb = sum(p.stat().st_size for p in original_dir.glob("*.jpg")) / 1024 / 1024
        logger.info(
            "抽帧完成: %s  帧数 %d  跳过重复 %d  占用 %.1fMB",
            batch_dir,
            len(records),
            skipped_diff,
            size_mb,
        )
        job_finish(
            result={
                "batch": batch,
                "frames": len(records),
                "skipped_diff": skipped_diff,
                "size_mb": round(size_mb, 1),
            }
        )
    except Exception as error:  # 后台线程里出错要让页面看得见
        logger.exception("抽帧失败")
        job_finish(error=str(error))


# ---------------------------------------------------------------------------
# 建库：清单 + build_bank（逻辑全在生产代码里）
# ---------------------------------------------------------------------------


def build_thread(batch, dropped):
    batch_dir = BATCH_ROOT / batch
    try:
        index = read_json(batch_dir / "index.json", {"frames": []})
        all_files = [frame["file"] for frame in index["frames"]]
        names = [name for name in all_files if name not in set(dropped)]
        if len(names) < 2:
            raise RuntimeError(f"保留帧太少（{len(names)} 张），至少 2 张")

        (batch_dir / "kept.json").write_text(
            json.dumps(
                {"dropped": sorted(dropped), "total": len(all_files)},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        job_update(total=len(names), note=f"准备建库：{len(names)} 帧")
        if BANK_PATH.exists():
            from pipeline.tasks.learn import archive_bank

            archive_bank(BANK_PATH)

        def progress(done, total, note):
            if job_stopping():
                raise RuntimeError("已手动停止")
            job_update(done=done, total=total, note=note)

        stats = build_bank(
            batch_dir / "original",
            BANK_PATH,
            model_path=MODEL_PATH,
            coreset_ratio=CORESET_RATIO,
            threshold_scale=THRESHOLD_SCALE,
            images=names,
            progress=progress,
            # 这些帧已经逐张人工挑过，不再按亮斑判据自动删图
            bright_filter=False,
        )
        stats["batch"] = batch
        stats["built_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        stats["model"] = Path(MODEL_PATH).name
        stats["model_path"] = str(MODEL_PATH)
        stats["coreset_ratio"] = CORESET_RATIO
        stats["threshold_scale"] = THRESHOLD_SCALE
        stats["kept"] = len(names)
        stats["dropped"] = len(dropped)
        (batch_dir / "build.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        job_finish(result=stats)
    except Exception as error:
        logger.exception("建库失败")
        job_finish(error=str(error))


# ---------------------------------------------------------------------------
# 测 drop 帧：拿被剔的帧当坏样本，逐张过生产检测器，报出/漏掉一目了然
# ---------------------------------------------------------------------------


def test_thread(batch, dropped):
    batch_dir = BATCH_ROOT / batch
    test_dir = batch_dir / "test"
    try:
        if not BANK_PATH.is_file():
            raise RuntimeError("bank 还没建，先建库再测")

        # 模型必须和建库用的是同一个，不然特征 shape/分布都对不上
        build = read_json(batch_dir / "build.json", None)
        if build and build.get("model_path"):
            built_with = Path(build["model_path"]).resolve()
            current = Path(MODEL_PATH).resolve()
            if built_with != current:
                raise RuntimeError(
                    f"建库用的模型是 {build['model']}，当前选的是 "
                    f"{Path(MODEL_PATH).name}，在顶栏切回去再测"
                )

        names = sorted(set(dropped))
        if not names:
            raise RuntimeError("这个批次没有 drop 的帧，没东西可测")

        test_dir.mkdir(parents=True, exist_ok=True)
        for old in test_dir.glob("*.jpg"):
            old.unlink()

        # 完全复用生产检测器：提特征、kNN、画框、三联图都是现成的
        from pipeline.vision.detector import VisionDetector

        detector = VisionDetector(
            bank=BANK_PATH, pending_dir=test_dir, model_path=MODEL_PATH
        )
        detector.load()
        records = []
        started = time.time()
        try:
            for order, name in enumerate(names, start=1):
                image = cv2.imread(str(batch_dir / "original" / name))
                if image is None:
                    raise RuntimeError(f"读图失败: {name}")

                frame_started = time.time()
                result = detector.detect_frame(image)
                record = {
                    "file": name,
                    "score": round(float(result["score"]), 4),
                    "threshold": float(result["threshold"]),
                    "status": result["status"],
                    "elapsed_ms": round((time.time() - frame_started) * 1000),
                }
                if result["upload_image_path"]:
                    # 异常帧把框选图搬到 test/<stem>_box.jpg，跟 drop 帧对应
                    stem = Path(name).stem
                    shutil.copy(
                        result["upload_image_path"], test_dir / f"{stem}_box.jpg"
                    )
                    record["box_image"] = f"{stem}_box.jpg"
                    # 临时文件用完即清，不留在 test/ 里
                    for temp in (
                        result["original_image_path"],
                        result["result_image_path"],
                        result["upload_image_path"],
                    ):
                        Path(temp).unlink(missing_ok=True)

                records.append(record)
                job_update(
                    done=order,
                    total=len(names),
                    note=f"已测 {order}/{len(names)} · {name} → "
                    f"{'报出' if record['status'] == 'anomaly' else '未报出'}",
                )
        finally:
            detector.close()

        reported = sum(1 for r in records if r["status"] == "anomaly")
        summary = {
            "batch": batch,
            "total": len(records),
            "reported": reported,
            "missed": len(records) - reported,
            "elapsed_s": round(time.time() - started, 1),
            "model": Path(MODEL_PATH).name,
            "tested_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "records": sorted(records, key=lambda r: -r["score"]),
        }
        (batch_dir / "test.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info(
            "drop 帧测分完成: 报出 %d / %d · 总耗时 %.1fs",
            reported,
            len(records),
            summary["elapsed_s"],
        )
        job_finish(result=summary)
    except Exception as error:
        logger.exception("drop 帧测分失败")
        job_finish(error=str(error))


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------


@app.get("/")
def page_setup():
    return render_template("curate_setup.html")


@app.get("/curate")
def page_curate():
    batch = request.args.get("batch", "")
    safe_batch(batch)
    return render_template("curate.html")


def resolve_video_dir(raw):
    """页面输入的目录：支持 ~、带引号的粘贴、相对路径（相对当前目录）。

    解析失败不抛错，交给 is_dir() 判否，页面会显示"不存在"并让你接着改。
    """
    text = (raw or "").strip().strip("'\"")
    if not text:
        return Path(VIDEO_DIR)
    try:
        path = Path(text).expanduser()
    except RuntimeError:  # 无法展开的 ~someuser
        path = Path(text)
    if not path.is_absolute():
        path = Path(VIDEO_DIR) / path
    try:
        return path.resolve()
    except OSError:
        return path


def remember_dir(path):
    """记住页面上选过的目录，下次重启不用重输（--video-dir 显式给出时以它为准）。"""
    if LAST_DIR_FILE is None:
        return
    try:
        Path(LAST_DIR_FILE).write_text(json.dumps(str(path)), encoding="utf-8")
    except OSError:
        pass


def video_shortcuts():
    """板上最可能放素材的几个位置，页面上做成一排可点的入口。"""
    items = []
    seen = set()
    for label, path in (
        ("仓库 video/", REPO_ROOT / "video"),
        ("用户目录", Path.home()),
        ("/media", Path("/media")),
        ("/mnt", Path("/mnt")),
        ("/data", Path("/data")),
    ):
        try:
            resolved = path.expanduser().resolve()
        except (OSError, RuntimeError):
            continue
        key = str(resolved)
        if key in seen or not resolved.is_dir():
            continue
        seen.add(key)
        items.append({"label": label, "dir": key})
    return items


VIDEO_META_CACHE = {}


def video_meta(path):
    """读视频时长/总帧数，页面上才能估出"这次会抽多少帧、占多少盘"。

    按 (路径, 修改时间, 大小) 缓存，翻目录来回切不重复解容器头。
    """
    try:
        stat = path.stat()
    except OSError:
        return {}
    key = (str(path), stat.st_mtime, stat.st_size)
    cached = VIDEO_META_CACHE.get(key)
    if cached is not None:
        return cached

    meta = {}
    cap = cv2.VideoCapture(str(path))
    try:
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
            count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if fps > 1 and count > 0:
                meta = {
                    "duration": round(count / fps, 1),
                    "fps": round(fps, 1),
                    "frames": int(count),
                }
    finally:
        cap.release()
    VIDEO_META_CACHE[key] = meta
    return meta


@app.get("/api/videos")
def api_videos():
    global VIDEO_DIR

    raw = request.args.get("dir")
    if raw is not None:
        VIDEO_DIR = resolve_video_dir(raw)
        logger.info("视频目录切换为: %s", VIDEO_DIR)
        remember_dir(VIDEO_DIR)

    directory = Path(VIDEO_DIR)
    payload = {
        "dir": str(directory),
        "parent": str(directory.parent) if directory.parent != directory else None,
        "exists": directory.is_dir(),
        "videos": [],
        "dirs": [],
        "dirs_more": 0,
        "shortcuts": video_shortcuts(),
    }
    if not payload["exists"]:
        return jsonify(payload)

    videos = []
    dirs = []
    try:
        entries = sorted(directory.iterdir())
    except OSError as error:
        payload["exists"] = False
        payload["error"] = f"读不了这个目录：{error.strerror or error}"
        return jsonify(payload)

    for path in entries:
        if path.name.startswith("."):
            continue
        try:
            if path.is_dir():
                dirs.append(path.name)
                continue
            if path.suffix.lower() not in VIDEO_SUFFIX:
                continue
            stat = path.stat()
        except OSError:
            continue
        entry = {
            "name": path.name,
            "size_mb": round(stat.st_size / 1024 / 1024, 1),
            "mtime": datetime.fromtimestamp(stat.st_mtime).strftime("%m-%d %H:%M"),
        }
        entry.update(video_meta(path))
        videos.append(entry)

    payload["dirs"] = dirs[:80]
    payload["dirs_more"] = max(0, len(dirs) - 80)
    payload["videos"] = videos
    return jsonify(payload)


@app.get("/api/batches")
def api_batches():
    batches = []
    for index_path in sorted(BATCH_ROOT.glob("*/index.json")):
        batch_dir = index_path.parent
        index = read_json(index_path, {"frames": []})
        kept = read_json(batch_dir / "kept.json", {})
        build = read_json(batch_dir / "build.json", None)
        batches.append(
            {
                "batch": batch_dir.name,
                "frames": len(index.get("frames", [])),
                "video": Path(index.get("video", "")).name,
                "created": datetime.fromtimestamp(index_path.stat().st_mtime).strftime(
                    "%m-%d %H:%M"
                ),
                "dropped": len(kept.get("dropped", [])),
                "built": build is not None,
            }
        )
    batches.sort(key=lambda item: item["created"], reverse=True)
    return jsonify({"root": str(BATCH_ROOT), "batches": batches})


@app.get("/api/batch")
def api_batch():
    batch_dir = safe_batch(request.args.get("batch", ""))
    index = read_json(batch_dir / "index.json", {"frames": []})
    kept = read_json(batch_dir / "kept.json", {"dropped": []})
    return jsonify(
        {
            "batch": batch_dir.name,
            "interval": index.get("interval"),
            "frames": index.get("frames", []),
            "dropped": kept.get("dropped", []),
            "build": read_json(batch_dir / "build.json", None),
            "test": read_json(batch_dir / "test.json", None),
            "bank": bank_info(),
            "model": model_info(),
        }
    )


@app.post("/api/extract")
def api_extract():
    payload = request.get_json(silent=True) or {}
    name = payload.get("video")
    if not name:
        return jsonify({"ok": False, "error": "没有选视频"}), 400
    if Path(name).name != name:
        return jsonify({"ok": False, "error": f"只接受文件名，不带路径: {name}"}), 400

    video_path = Path(VIDEO_DIR) / name
    if not video_path.is_file():
        return jsonify({"ok": False, "error": f"视频不存在: {name}"}), 404

    interval = float(payload.get("interval") or 0.5)
    diff = float(payload.get("diff", 1.0))
    limit = int(payload.get("limit") or 0)
    quality = int(payload.get("quality") or 85)

    batch = unique_batch(Path(name).stem)
    if not job_start("extract", batch=batch):
        return jsonify({"ok": False, "error": "已有任务在跑，等它结束"}), 409

    spawn_job(
        extract_thread, video_path, interval, diff, limit, quality, batch
    )
    return jsonify({"ok": True, "batch": batch})


@app.post("/api/build")
def api_build():
    payload = request.get_json(silent=True) or {}
    batch_dir = safe_batch(payload.get("batch", ""))
    dropped = payload.get("dropped") or []
    if not isinstance(dropped, list):
        return jsonify({"ok": False, "error": "dropped 必须是数组"}), 400

    if not job_start("build", batch=batch_dir.name):
        return jsonify({"ok": False, "error": "已有任务在跑，等它结束"}), 409

    spawn_job(build_thread, batch_dir.name, dropped)
    return jsonify({"ok": True})


@app.post("/api/kept")
def api_kept():
    payload = request.get_json(silent=True) or {}
    batch_dir = safe_batch(payload.get("batch", ""))
    dropped = payload.get("dropped")
    if not isinstance(dropped, list):
        return jsonify({"ok": False, "error": "dropped 必须是数组"}), 400

    index = read_json(batch_dir / "index.json", {"frames": []})
    known = {frame["file"] for frame in index["frames"]}
    unknown = [name for name in dropped if name not in known]
    if unknown:
        return jsonify({"ok": False, "error": f"未知文件: {unknown[:3]}"}), 400

    (batch_dir / "kept.json").write_text(
        json.dumps(
            {"dropped": sorted(dropped), "total": len(known)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("保留清单已更新: 剔除 %d / 共 %d", len(dropped), len(known))
    return jsonify({"ok": True, "dropped": len(dropped), "total": len(known)})


@app.get("/api/job")
def api_job():
    return jsonify(job_snapshot())


@app.post("/api/job/stop")
def api_job_stop():
    with JOB_LOCK:
        if JOB["finished"]:
            return jsonify({"ok": False, "error": "没有正在跑的任务"}), 409
        JOB["stop"] = True
    return jsonify({"ok": True})


@app.get("/api/bank")
def api_bank():
    return jsonify(bank_info())


@app.get("/api/models")
def api_models():
    return jsonify(model_info())


@app.post("/api/model")
def api_model():
    global MODEL_PATH, MODEL_DIR

    payload = request.get_json(silent=True) or {}
    raw = str(payload.get("path") or "").strip().strip('"').strip("'")
    if not raw:
        return jsonify({"ok": False, "error": "没有填路径"}), 400

    path = Path(raw).expanduser()
    if not path.is_absolute():
        # 相对路径先按启动目录（cwd）解析，找不到再按 models/ 目录
        candidate = Path.cwd() / path
        path = candidate if candidate.is_file() else MODEL_DIR / path
    path = path.resolve()
    if not path.is_file():
        return jsonify({"ok": False, "error": f"文件不存在: {path}"}), 404

    MODEL_PATH = path
    MODEL_DIR = path.parent
    remember_model(path)
    logger.info("建库模型切换为: %s", path)
    return jsonify({"ok": True, "current": str(path), "name": path.name})


@app.post("/api/test")
def api_test():
    payload = request.get_json(silent=True) or {}
    batch_dir = safe_batch(payload.get("batch", ""))
    dropped = payload.get("dropped")
    if dropped is None:
        # 页面没传就用 kept.json 里那份，命令行场景也能直接跑
        kept = read_json(batch_dir / "kept.json", None)
        dropped = (kept or {}).get("dropped", [])
    if not isinstance(dropped, list):
        return jsonify({"ok": False, "error": "dropped 必须是数组"}), 400
    if not BANK_PATH.is_file():
        return jsonify({"ok": False, "error": "bank 还没建，先建库"}), 400

    if not job_start("test", batch=batch_dir.name):
        return jsonify({"ok": False, "error": "已有任务在跑，等它结束"}), 409

    spawn_job(test_thread, batch_dir.name, dropped)
    return jsonify({"ok": True})


@app.get("/api/test-result")
def api_test_result():
    batch_dir = safe_batch(request.args.get("batch", ""))
    return jsonify(read_json(batch_dir / "test.json", None) or {"batch": batch_dir.name})


@app.get("/frames/thumb/<batch>/<path:name>")
def frame_thumb(batch, name):
    return send_file(batch_file(safe_batch(batch), "thumbs", name), max_age=3600)


@app.get("/frames/test/<batch>/<path:name>")
def frame_test(batch, name):
    return send_file(batch_file(safe_batch(batch), "test", name), max_age=3600)


@app.get("/frames/original/<batch>/<path:name>")
def frame_original(batch, name):
    return send_file(batch_file(safe_batch(batch), "original", name), max_age=3600)


# ---------------------------------------------------------------------------
# 启动
# ---------------------------------------------------------------------------


def local_ipv4s():
    """板上双网段时，Flask 横幅只打默认路由那张网卡，自己列一遍更靠谱。"""
    try:
        output = subprocess.run(
            ["ip", "-4", "-o", "addr", "show"],
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    addrs = []
    for line in output.splitlines():
        match = re.match(r"\d+:\s+(\S+)\s+inet\s+(\d+\.\d+\.\d+\.\d+)/", line)
        if match and not match.group(2).startswith("127."):
            addrs.append((match.group(1), match.group(2)))
    return addrs


def cli_build(args):
    """手动建库：不进网页，直接把某个批次的保留帧建成 bank。

    剔除清单从批次的 kept.json 读（页面上按 S 保存过的那份）；
    没有就全用。额外要剔的可以 --drop 补充。
    """
    global BATCH_ROOT, MODEL_PATH, LAST_MODEL_FILE

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    BATCH_ROOT = Path(args.batch_root).expanduser().resolve()
    LAST_MODEL_FILE = BATCH_ROOT / ".model"
    if args.model:
        MODEL_PATH = Path(args.model).expanduser().resolve()
    else:
        remembered_model = read_json(LAST_MODEL_FILE, None)
        if isinstance(remembered_model, str) and Path(remembered_model).is_file():
            MODEL_PATH = Path(remembered_model)
    if not Path(MODEL_PATH).is_file():
        raise SystemExit(f"模型文件不存在: {MODEL_PATH}（用 --model 指一个 .bin）")

    batch_dir = BATCH_ROOT / args.build
    index = read_json(batch_dir / "index.json", None)
    if not index or not index.get("frames"):
        raise SystemExit(f"批次不存在或没有 index.json: {batch_dir}")

    all_files = [frame["file"] for frame in index["frames"]]
    kept = read_json(batch_dir / "kept.json", {"dropped": []}) or {"dropped": []}
    dropped = set(kept.get("dropped") or [])
    dropped.update(args.drop or [])
    names = [name for name in all_files if name not in dropped]
    if len(names) < 2:
        raise SystemExit(f"保留帧太少（{len(names)} 张），至少 2 张")

    logger.info(
        "手动建库: 批次 %s  共 %d 帧  剔除 %d  参与 %d",
        args.build, len(all_files), len(dropped), len(names),
    )
    logger.info("模型: %s", MODEL_PATH)

    if BANK_PATH.exists():
        from pipeline.tasks.learn import archive_bank

        archive_bank(BANK_PATH)

    stats = build_bank(
        batch_dir / "original",
        BANK_PATH,
        model_path=MODEL_PATH,
        coreset_ratio=CORESET_RATIO,
        threshold_scale=THRESHOLD_SCALE,
        images=names,
        bright_filter=False,
    )
    stats["batch"] = args.build
    stats["built_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    stats["model"] = Path(MODEL_PATH).name
    stats["model_path"] = str(MODEL_PATH)
    stats["coreset_ratio"] = CORESET_RATIO
    stats["threshold_scale"] = THRESHOLD_SCALE
    stats["kept"] = len(names)
    stats["dropped"] = len(dropped)
    (batch_dir / "build.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "建库完成: %d 帧参与 · memory %d 条 · 阈值 %.4f · bank %s",
        stats["kept"], stats["memory"], stats["threshold"], stats["bank"],
    )


def main():
    global BATCH_ROOT, VIDEO_DIR, LAST_DIR_FILE, MODEL_PATH, LAST_MODEL_FILE

    parser = argparse.ArgumentParser(
        description="正常样本一条龙（抽帧 / 挑图 / 建库）。"
        "手动建库：--build 批次名",
    )
    parser.add_argument(
        "--build", metavar="批次名", default=None,
        help="不进网页，直接给这个批次建库（剔除清单用批次里的 kept.json）",
    )
    parser.add_argument(
        "--drop", nargs="*", default=None, metavar="文件名",
        help="配合 --build，额外再剔掉的帧，如 --drop 000003.jpg 000007.jpg",
    )
    parser.add_argument(
        "--video-dir",
        default=None,
        help="启动时打开的视频目录；不给就用上次页面上用过的，再没有就仓库根 video/",
    )
    parser.add_argument(
        "--batch-root", default=str(BATCH_ROOT), help="批次输出根目录"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="建库用的 BPU 模型 .bin；不给就用上次页面上选过的，再没有就用生产默认那个",
    )
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8010, help="监听端口")
    args = parser.parse_args()

    if args.build:
        cli_build(args)
        return

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    BATCH_ROOT = Path(args.batch_root).expanduser().resolve()
    BATCH_ROOT.mkdir(parents=True, exist_ok=True)
    LAST_DIR_FILE = BATCH_ROOT / ".video_dir"
    LAST_MODEL_FILE = BATCH_ROOT / ".model"

    if args.video_dir:
        VIDEO_DIR = Path(args.video_dir).expanduser().resolve()
    else:
        remembered = read_json(LAST_DIR_FILE, None)
        if isinstance(remembered, str) and Path(remembered).is_dir():
            VIDEO_DIR = Path(remembered)
        else:
            VIDEO_DIR = REPO_ROOT / "video"

    if args.model:
        MODEL_PATH = Path(args.model).expanduser().resolve()
    else:
        remembered_model = read_json(LAST_MODEL_FILE, None)
        if isinstance(remembered_model, str) and Path(remembered_model).is_file():
            MODEL_PATH = Path(remembered_model)

    logger.info("视频目录: %s", VIDEO_DIR)
    if not VIDEO_DIR.is_dir():
        logger.warning("视频目录不存在，页面上改一下路径即可")

    logger.info("建库模型: %s", MODEL_PATH)
    if not Path(MODEL_PATH).is_file():
        logger.warning("模型文件不存在，建库前在页面上换一个 .bin")

    logger.info("批次目录: %s", BATCH_ROOT)
    logger.info("bank 路径: %s（%s）", BANK_PATH, "已存在" if BANK_PATH.exists() else "尚无")

    addrs = local_ipv4s()
    if addrs:
        for ifname, ip in addrs:
            logger.info("打开: http://%s:%d/   (%s)", ip, args.port, ifname)
    else:
        logger.info("端口 %d 已监听（列不出网卡，用 ip addr 自查）", args.port)

    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
