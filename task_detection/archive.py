"""纯逻辑：异常留证与归档。

待确认图保存（原图 + 叠加可视化）和人工裁决后的三级归档
（待确认 → 停机/误报）。不依赖硬件模块。
"""

import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def draw_overlay(bgr, anomaly_map, score, threshold, raw_cut, box):
    """原图叠加异常热区、峰值点和状态文字，返回叠加图。"""
    overlay = bgr.copy()
    active = anomaly_map > raw_cut
    if np.any(active):
        peak = float(anomaly_map.max())
        intensity = np.clip((anomaly_map - raw_cut) / max(peak - raw_cut, 1e-6), 0, 1)
        heat = cv2.applyColorMap((intensity * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        blended = cv2.addWeighted(bgr, 0.45, heat, 0.55, 0)
        overlay[active] = blended[active]
        y, x = np.unravel_index(np.argmax(anomaly_map), anomaly_map.shape)
        cv2.circle(overlay, (int(x), int(y)), 9, (0, 0, 0), 4)
        cv2.circle(overlay, (int(x), int(y)), 9, (255, 255, 255), 2)
    if box:
        cv2.rectangle(overlay, (box[0], box[1]), (box[2], box[3]), (0, 255, 255), 2)
    status = "ANOMALY" if score > threshold else "NORMAL"
    cv2.putText(
        overlay,
        f"{status} score={score:.4f} th={threshold:.2f}",
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255) if score > threshold else (90, 200, 95),
        2,
    )
    return overlay


def save_pending(result, pending_dir):
    """异常帧留证：原图 + 叠加图写入待确认目录，回填 result['files']。"""
    pending_dir = Path(pending_dir)
    pending_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    jpeg_path = pending_dir / f"{stamp}.jpg"
    overlay_path = pending_dir / f"{stamp}_overlay.jpg"
    jpeg_path.write_bytes(result["jpeg"])
    overlay = draw_overlay(
        result["bgr"],
        result["anomaly_map"],
        result["score"],
        result["threshold"],
        result["raw_cut"],
        result["box"],
    )
    cv2.imwrite(str(overlay_path), overlay)
    result["files"] = [jpeg_path, overlay_path]
    logger.info("异常待确认图片已保存: %s", jpeg_path)


def archive_result(result, target_dir):
    """人工裁决后把待确认图片移动归档（停机/误报目录）。"""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    moved = []
    for source in result.get("files", []):
        source = Path(source)
        if not source.exists():
            continue
        target = target_dir / source.name
        source.replace(target)
        moved.append(target)
    logger.info("异常图片已归档到 %s（%d 个文件）", target_dir, len(moved))
    return moved
