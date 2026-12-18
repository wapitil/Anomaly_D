"""纯逻辑：异常留证与归档。

待确认异常保存原图和二联图；人工裁决后移动到停机或误报目录。
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def draw_comparison(jpeg, anomaly_map, raw_cut, score):
    """生成原图与异常区域图的左右二联图。"""
    original = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError("留证原图解码失败")

    height, width = original.shape[:2]
    marked = original.copy()
    peak = float(anomaly_map.max())
    baseline = float(np.median(anomaly_map))
    # 仅影响展示：从中等响应到峰值连续着色，弱背景保持原图。
    if peak > raw_cut and peak > baseline:
        relative = np.clip((anomaly_map - baseline) / (peak - baseline), 0, 1)
        strength = np.clip((relative - 0.18) / 0.82, 0, 1)
        strength = cv2.resize(strength, (width, height), interpolation=cv2.INTER_LINEAR)
        strength = np.clip((strength - 0.015) / 0.985, 0, 1)
        colors = cv2.applyColorMap(
            (np.clip(0.34 + 0.66 * strength, 0, 1) * 255).astype(np.uint8),
            cv2.COLORMAP_TURBO,
        )
        alpha = (np.minimum(strength * 2.4, 1) * 0.34)[:, :, None]
        marked = np.rint(marked * (1 - alpha) + colors * alpha).astype(np.uint8)

    label = f"Score: {score:.4f}"
    (text_width, text_height), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
    )
    cv2.rectangle(
        marked, (4, 4), (12 + text_width, 12 + text_height + baseline),
        (0, 0, 0), -1,
    )
    cv2.putText(
        marked, label, (8, 8 + text_height), cv2.FONT_HERSHEY_SIMPLEX,
        0.9, (255, 255, 255), 2,
    )
    return np.concatenate((original, marked), axis=1)


def save_pending(result, pending_dir):
    """异常帧留证：按拍摄日期保存原图和二联图。"""
    captured_at = datetime.now()
    day_dir = Path(pending_dir) / captured_at.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    stamp = captured_at.strftime('%Y%m%d_%H%M%S_%f') + result.get('event_id', '')
    original_path = day_dir / f"{stamp}.jpg"
    comparison_path = day_dir / f"{stamp}_comparison.jpg"
    original_path.write_bytes(result["jpeg"])
    comparison = draw_comparison(
        result["jpeg"], result["anomaly_map"], result["raw_cut"],
        result["score"],
    )
    if not cv2.imwrite(str(comparison_path), comparison):
        raise OSError(f"二联图保存失败：{comparison_path}")
    if result.get('event_id'):
        for path in (original_path, comparison_path):
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
        for directory in (day_dir, day_dir.parent, day_dir.parent.parent):
            fd = os.open(directory, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    result["files"] = [original_path, comparison_path]
    result["captured_at"] = captured_at.isoformat(timespec="seconds")
    logger.debug("[检测] 原图和二联图已保存：%s", day_dir)


def archive_result(result, target_dir):
    """按拍摄日期将两张留证图片移动到停机或误报目录。"""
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
