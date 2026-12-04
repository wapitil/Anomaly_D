"""纯逻辑：异常留证与归档。

待确认异常保存原图和二联图；人工裁决后移动到停机或误报目录。
"""

import logging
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
    peak_y, peak_x = np.unravel_index(np.argmax(anomaly_map), anomaly_map.shape)
    peak = float(anomaly_map[peak_y, peak_x])
    baseline = float(np.median(anomaly_map))
    # 展示阈值只用于定位，不改变检测分数及报警阈值。
    focus_cut = max(raw_cut, baseline + 0.8 * (peak - baseline))
    localized = False
    if peak > focus_cut:
        active = (anomaly_map > focus_cut).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(active, 8)
        region = labels[peak_y, peak_x]
        if region and stats[region, cv2.CC_STAT_AREA] <= active.size * 0.15:
            heat_mask = cv2.resize(
                (labels == region).astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            tint = np.zeros_like(marked)
            tint[:] = (48, 48, 220)
            blended = cv2.addWeighted(marked, 0.68, tint, 0.32, 0)
            marked[heat_mask] = blended[heat_mask]
            contours, _ = cv2.findContours(
                heat_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(marked, contours, -1, (0, 0, 180), 2)
            localized = True

    label = f"Score: {score:.4f}" if localized else f"Score: {score:.4f}  Location unclear"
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
    stamp = captured_at.strftime("%Y%m%d_%H%M%S_%f")
    original_path = day_dir / f"{stamp}.jpg"
    comparison_path = day_dir / f"{stamp}_comparison.jpg"
    original_path.write_bytes(result["jpeg"])
    comparison = draw_comparison(
        result["jpeg"], result["anomaly_map"], result["raw_cut"],
        result["score"],
    )
    if not cv2.imwrite(str(comparison_path), comparison):
        original_path.unlink(missing_ok=True)
        raise OSError(f"二联图保存失败：{comparison_path}")
    result["files"] = [original_path, comparison_path]
    result["captured_at"] = captured_at.isoformat(timespec="seconds")
    logger.info("[检测] 原图和二联图已保存：%s", day_dir)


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
    logger.info("[检测] 图片已归档：%s（%d 个文件）", target_dir, len(moved))
    return moved
