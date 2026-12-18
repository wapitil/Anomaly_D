"""纯逻辑：异常留证与归档。

待确认异常只存原始 JPEG；旧双文件记录仍按列表归档。
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


def geometry(size, model, mask, box):
    """按遮罩分成最多三个水平矩形，像素框右下端点不包含。"""
    width, height = size
    w, h = model
    border = int(mask.get('border', 0))
    top = max(border, int(mask.get('top', 0)))
    cw = int(mask.get('corner_width', 0))
    ch = int(mask.get('corner_height', 0)) if cw > border else 0

    def scale(x, y, right, bottom):
        return [x * width // w, y * height // h,
                (right * width + w - 1) // w, (bottom * height + h - 1) // h]

    edges = sorted({top, h - border, *(y for y in (ch, h - ch) if top < y < h - border)})
    roi = []
    for y, end in zip(edges, edges[1:]):
        x = cw if y < ch or end > h - ch else border
        if x * 2 < w and top < h - border:
            roi.append(scale(x, y, w - x, end))
    return dict(detect_roi=roi, defect_boxes=[scale(*box)] if box is not None else [])


def save_pending(result, pending_dir):
    """异常帧留证：按拍摄日期保存原图。"""
    captured_at = datetime.fromisoformat(result["captured_at"]).astimezone() if "captured_at" in result else datetime.now()
    day_dir = Path(pending_dir) / captured_at.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    stamp = captured_at.strftime('%Y%m%d_%H%M%S_%f') + result.get('event_id', '')
    original_path = day_dir / f"{stamp}.jpg"
    original_path.write_bytes(result["jpeg"])
    if result.get('event_id'):
        for path in (original_path,):
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
        for directory in (day_dir, day_dir.parent, day_dir.parent.parent):
            fd = os.open(directory, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    result["files"] = [original_path]
    result.setdefault("captured_at", captured_at.isoformat())
    logger.debug("[检测] 原图已保存：%s", day_dir)


def archive_result(result, target_dir):
    """按拍摄日期将留证图片移动到停机或误报目录。"""
    target_dir = Path(target_dir)
    moved = []
    for source in result.get("files", []):
        source = Path(source)
        if not source.exists():
            continue
        day = source.parent.name
        target_day = target_dir / day
        target_day.mkdir(parents=True, exist_ok=True)
        target = target_day / source.name
        source.replace(target)
        moved.append(target)
    logger.debug("[检测] 图片已归档：%s（%d 个文件）", target_dir, len(moved))
    return moved


def append_test_record(result, false_dir):
    """追加测试模式样本清单，供三天测试后汇总与复核。"""
    record_path = Path(false_dir) / "test_mode.jsonl"
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "captured_at": result["captured_at"],
        "score": result["score"],
        "threshold": result["threshold"],
        "peak": result["peak"],
        "bright_rejected": result.get("bright_rejected", False),
        "bright_diff": result.get("bright_diff", 0.0),
        "files": [str(path) for path in result.get("files", [])],
        "review_label": "false_positive",
    }
    with record_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
