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


def draw_overlay(jpeg, score, box, model_size):
    """在相机原始分辨率的图像上标注检测框和分数。"""
    overlay = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if overlay is None:
        raise ValueError("留证原图解码失败")
    if box:
        model_width, model_height = model_size
        height, width = overlay.shape[:2]
        x1, y1, x2, y2 = box
        scaled_box = (
            (round(x1 * width / model_width), round(y1 * height / model_height)),
            (round(x2 * width / model_width), round(y2 * height / model_height)),
        )
        cv2.rectangle(overlay, *scaled_box, (0, 255, 255), 3)
    label = f"Score: {score:.4f}"
    (text_width, text_height), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
    )
    cv2.rectangle(
        overlay, (4, 4), (12 + text_width, 12 + text_height + baseline),
        (0, 0, 0), -1,
    )
    cv2.putText(
        overlay, label, (8, 8 + text_height), cv2.FONT_HERSHEY_SIMPLEX,
        0.9, (255, 255, 255), 2,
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
        result["jpeg"], result["score"], result["box"],
        (result["bgr"].shape[1], result["bgr"].shape[0]),
    )
    cv2.imwrite(str(overlay_path), overlay)
    result["files"] = [jpeg_path, overlay_path]
    logger.info("[检测] 异常图片已保存：%s", jpeg_path)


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
    logger.info("[检测] 图片已归档：%s（%d 个文件）", target_dir, len(moved))
    return moved
