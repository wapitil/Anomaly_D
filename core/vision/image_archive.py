import logging
from datetime import datetime
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)


def save_low_fabric_images(result, archive_dir, captured_at=None):
    """把布面不足的原画面和区域叠加图保存成二联图。"""
    captured_at = captured_at or datetime.now()
    date_dir = (
        Path(archive_dir) / "布面太少测试" / captured_at.strftime("%Y-%m-%d")
    )
    date_dir.mkdir(parents=True, exist_ok=True)

    image_id = captured_at.strftime("%H%M%S_%f")
    result_path = date_dir / f"low_fabric_{image_id}_result.jpg"

    small_image = result["small_image"]
    fabric_mask = result["fabric_mask"]

    # 绿色表示识别到的有效布面，红色表示被排除的区域。
    colors = small_image.copy()
    colors[fabric_mask > 0] = (0, 200, 0)
    colors[fabric_mask == 0] = (0, 0, 255)
    marked_image = cv2.addWeighted(small_image, 0.65, colors, 0.35, 0)
    comparison = cv2.hconcat((small_image, marked_image))

    if not cv2.imwrite(str(result_path), comparison):
        raise RuntimeError(f"布面不足二联图保存失败: {result_path}")

    logger.info("布面不足二联图已保存: %s", result_path)
    return result_path


def save_anomaly_images(result, archive_dir, category):
    """把异常原图、320x180 图片和三联图按处理结果归档。"""
    source_path = Path(result["original_image_path"])
    result_source_path = Path(result["result_image_path"])
    upload_source_path = Path(result["upload_image_path"])
    if not source_path.is_file():
        raise RuntimeError(f"待归档的异常原图不存在: {source_path}")
    if not result_source_path.is_file():
        raise RuntimeError(f"待归档的异常三联图不存在: {result_source_path}")

    captured_at = result["detected_at"]
    date_dir = Path(archive_dir) / category / captured_at.strftime("%Y-%m-%d")
    date_dir.mkdir(parents=True, exist_ok=True)

    image_id = captured_at.strftime("%H%M%S_%f")
    original_path = date_dir / f"anomaly_{image_id}_original.jpg"
    small_path = date_dir / f"anomaly_{image_id}_320x180.jpg"
    result_path = date_dir / f"anomaly_{image_id}_result.jpg"

    original_image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if original_image is None:
        raise RuntimeError(f"异常原图读取失败: {source_path}")

    small_image = cv2.resize(original_image, (320, 180), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(small_path), small_image):
        raise RuntimeError(f"异常缩略图保存失败: {small_path}")

    source_path.replace(original_path)
    result_source_path.replace(result_path)
    upload_source_path.unlink(missing_ok=True)

    logger.info(
        "异常图片已归档: category=%s original=%s small=%s result=%s",
        category,
        original_path,
        small_path,
        result_path,
    )
    return original_path, small_path, result_path
