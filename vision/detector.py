"""一帧怎么判异常：VisionDetector 做完整检测，异常图归档函数也在这里。"""

import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from vision.camera import open_camera
from vision.learn import (
    PATCH_COLUMNS,
    PATCH_COUNT,
    PATCH_ROWS,
    ExactNearestIndex,
    make_patch_embeddings,
    make_valid_patch_grid,
)
from vision.model import (
    DEFAULT_MODEL_PATH,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    BpuFeatureExtractor,
)
from vision.roi import (
    DEFAULT_FABRIC_POINTS,
    find_fabric_mask,
    make_output_pair,
)

logger = logging.getLogger(__name__)


def _anomaly_box(valid_grid, patch_distances):
    """把 patch 分数还原成异常图，框出最可疑区域。

    返回 (模型坐标框, 归一化分数图, 有效像素图)；框已含 4px 外扩边距。
    """
    score_grid = np.full((PATCH_ROWS, PATCH_COLUMNS), np.nan, dtype=np.float32)
    score_grid[valid_grid] = patch_distances

    anomaly_map = cv2.resize(
        np.nan_to_num(score_grid, nan=0.0),
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )
    anomaly_map = cv2.GaussianBlur(anomaly_map, (0, 0), sigmaX=4, sigmaY=4)

    valid_pixels = cv2.resize(
        valid_grid.astype(np.uint8),
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    anomaly_map[~valid_pixels] = np.nan

    map_scores = anomaly_map[valid_pixels]
    low = float(np.percentile(map_scores, 5))
    high = max(float(np.percentile(map_scores, 99)), low + 1e-6)
    normalized_scores = np.clip((anomaly_map - low) / (high - low), 0.0, 1.0)

    red_mask = np.zeros(anomaly_map.shape, dtype=np.uint8)
    red_mask[np.isfinite(anomaly_map) & (normalized_scores >= 0.75)] = 255
    kernel = np.ones((5, 5), dtype=np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        red_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    contours = [contour for contour in contours if cv2.contourArea(contour) >= 12]

    # 优先使用连通区域框选；没有明显区域时退回到最高分 patch。
    if contours:
        main_contour = max(contours, key=cv2.contourArea)
        x, y, width, height = cv2.boundingRect(main_contour)
        left, top = x, y
        right, bottom = x + width - 1, y + height - 1
    else:
        row, column = np.unravel_index(np.nanargmax(score_grid), score_grid.shape)
        left = round(column * IMAGE_WIDTH / PATCH_COLUMNS)
        top = round(row * IMAGE_HEIGHT / PATCH_ROWS)
        right = round((column + 1) * IMAGE_WIDTH / PATCH_COLUMNS) - 1
        bottom = round((row + 1) * IMAGE_HEIGHT / PATCH_ROWS) - 1

    left = max(0, left - 4)
    top = max(0, top - 4)
    right = min(IMAGE_WIDTH - 1, right + 4)
    bottom = min(IMAGE_HEIGHT - 1, bottom + 4)
    return (left, top, right, bottom), normalized_scores, valid_pixels


class VisionDetector:
    def __init__(
        self,
        bank,
        pending_dir,
        model_path=DEFAULT_MODEL_PATH,
        fabric_points=DEFAULT_FABRIC_POINTS,
        safety_margin=0,
        minimum_model_ratio=0.80,
        minimum_valid_patches=40,
    ):
        self.model_path = Path(model_path)
        self.bank = Path(bank)
        self.pending_dir = Path(pending_dir)
        self.fabric_points = tuple(fabric_points)
        # 阈值和布面参考色都以 normal bank 为唯一来源，load() 之前保持未加载。
        self.color_threshold = None
        self.fabric_colors = None
        self.safety_margin = safety_margin
        self.minimum_model_ratio = minimum_model_ratio
        self.minimum_valid_patches = minimum_valid_patches
        self.normal_index = None
        self.threshold = None
        self.extractor = None
        self.cap = None

    def load(self):
        # bank 文件不存在直接报错；缺字段由 np.load 抛 KeyError 兜底。
        if not self.bank.is_file():
            raise RuntimeError(f"没有找到 PatchCore normal bank: {self.bank}")
        with np.load(self.bank) as saved:
            # normal bank 的阈值和布面颜色会随学习结果一起保存。
            normal_features = saved["normal_features"].astype(np.float32)
            self.threshold = float(saved["threshold"])
            self.color_threshold = float(saved["color_threshold"])
            self.fabric_colors = saved["fabric_colors"].astype(np.float32)

        # 用 normal bank 建立最近邻索引，后面每个 patch 都和它比较。
        self.normal_index = ExactNearestIndex(normal_features)

        # 启动常驻 BPU 特征提取进程，正式检测时重复使用。
        self.extractor = BpuFeatureExtractor(model_path=self.model_path)
        self.extractor.start()
        logger.info(
            "PatchCore detector loaded: bank=%s memory=%d threshold=%.6f "
            "color_threshold=%.2f",
            self.bank,
            len(normal_features),
            self.threshold,
            self.color_threshold,
        )

    def open(self):
        self.cap = open_camera()

        # 检测器在车出发前已经完成摄像头预热。
        for _ in range(5):
            self.cap.read()

    def detect_once(self):
        # 一次检测只读取一帧，检测本体在 detect_frame。
        if self.cap is None:
            raise RuntimeError("摄像头还没有打开")
        ok, frame_bgr = self.cap.read()
        if not ok or frame_bgr is None:
            raise RuntimeError("摄像头读取画面失败")
        return self.detect_frame(frame_bgr)

    def detect_frame(self, frame_bgr):
        # 对给定的一帧做完整检测：先判断布面，再提取特征，最后给出整图分数。
        # 生产走 detect_once（摄像头取帧）；测试脚本用视频/图片帧直接调这里。
        if self.extractor is None or self.normal_index is None:
            raise RuntimeError("PatchCore detector 还没有加载")

        # 每帧重新判断布面：返回 (缩小整图, 布面掩码, 判定方式, 颜色占比, 边界占比)。
        frame_small, fabric_mask, fabric_mode, color_ratio, _ = find_fabric_mask(
            frame_bgr,
            self.fabric_points,
            self.color_threshold,
            safety_margin=self.safety_margin,
            reference_colors=self.fabric_colors,
        )

        # 模型只看布面区域及有限上下文，保存和上报仍使用摄像头完整原图。
        model_image, model_mask = make_output_pair(frame_small, fabric_mask)

        # 只在有效布面 patch 足够多时进入 PatchCore，避免背景影响分数。
        valid_grid = make_valid_patch_grid(model_mask)
        valid_count = int(valid_grid.sum())
        model_ratio = cv2.countNonZero(model_mask) / model_mask.size
        if (
            model_ratio < self.minimum_model_ratio
            or valid_count < self.minimum_valid_patches
        ):
            # 布面太少属于测试数据，不进入模型判断。
            logger.info(
                "当前画面布面太少，跳过: mode=%s color=%.1f%% "
                "model=%.1f%% valid_patches=%d/%d",
                fabric_mode,
                color_ratio * 100,
                model_ratio * 100,
                valid_count,
                PATCH_COUNT,
            )
            return {
                "status": "skipped",
                "fabric_mode": fabric_mode,
                "score": None,
                "threshold": None,
                "model_ratio": model_ratio,
                "valid_patch_count": valid_count,
                "small_image": frame_small,
                "fabric_mask": model_mask,
                "anomaly_box": None,
                "detected_at": datetime.now(),
                "original_image_path": "",
                "result_image_path": "",
                "upload_image_path": "",
            }

        # 从有效布面提取两层特征，并与 normal bank 比较。
        layer2, layer3 = self.extractor.extract(model_image)

        patches = make_patch_embeddings(layer2, layer3)

        valid_patches = patches[valid_grid.reshape(-1)]

        # 每个 patch 取到正常库的最小距离，整张图用最大距离作为异常分数。
        patch_distances, _ = self.normal_index.search(valid_patches)
        score = float(patch_distances.max())

        # 分数超过学习得到的阈值才算异常，并生成后续上报和归档需要的图片。
        if score > self.threshold:
            captured_at = datetime.now()
            original_path, result_path, upload_path, box = self._save_detection_images(
                frame_bgr,
                valid_grid,
                patch_distances,
                captured_at,
            )
            return {
                "status": "anomaly",
                "fabric_mode": fabric_mode,
                "score": score,
                "threshold": self.threshold,
                "model_ratio": model_ratio,
                "valid_patch_count": valid_count,
                "small_image": None,
                "fabric_mask": None,
                "anomaly_box": list(box),
                "detected_at": captured_at,
                "original_image_path": str(original_path),
                "result_image_path": str(result_path),
                "upload_image_path": str(upload_path),
            }

        return {
            "status": "normal",
            "fabric_mode": fabric_mode,
            "score": score,
            "threshold": self.threshold,
            "model_ratio": model_ratio,
            "valid_patch_count": valid_count,
            "small_image": None,
            "fabric_mask": None,
            "anomaly_box": None,
            "detected_at": None,
            "original_image_path": "",
            "result_image_path": "",
            "upload_image_path": "",
        }

    def _save_detection_images(
        self, original_image, valid_grid, patch_distances, captured_at
    ):
        # 定位最可疑区域，并拿到热力图数据。
        (
            (left, top, right, bottom),
            normalized_scores,
            valid_pixels,
        ) = _anomaly_box(valid_grid, patch_distances)

        # 框选坐标从模型的 320x180 坐标系换回摄像头原图尺寸。
        image_height, image_width = original_image.shape[:2]
        scale_x = image_width / IMAGE_WIDTH
        scale_y = image_height / IMAGE_HEIGHT
        left = round(left * scale_x)
        top = round(top * scale_y)
        right = round((right + 1) * scale_x) - 1
        bottom = round((bottom + 1) * scale_y) - 1

        # 框选坐标从模型的 320x180 坐标系换回摄像头原图尺寸。
        boxed = original_image.copy()
        line_width = max(2, round(2 * scale_x))
        cv2.rectangle(
            boxed,
            (left, top),
            (right, bottom),
            (35, 65, 245),
            line_width,
            cv2.LINE_AA,
        )

        heatmap_bgr = cv2.applyColorMap(
            (np.nan_to_num(normalized_scores, nan=0.0) * 255).astype(np.uint8),
            cv2.COLORMAP_JET,
        )
        heatmap_bgr = cv2.resize(
            heatmap_bgr,
            (image_width, image_height),
            interpolation=cv2.INTER_LINEAR,
        )
        valid_full = cv2.resize(
            valid_pixels.astype(np.uint8),
            (image_width, image_height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        heatmap_overlay = original_image.copy()
        blended = cv2.addWeighted(
            original_image,
            0.55,
            heatmap_bgr,
            0.45,
            0,
        )
        heatmap_overlay[valid_full] = blended[valid_full]

        # 三联图给现场人员查看，YOLO 图单独压缩后用于接口上报。
        panel_width = min(640, image_width)
        panel_height = round(image_height * panel_width / image_width)
        panels = []
        for title, panel in (
            ("ORIGINAL", original_image),
            ("HEATMAP", heatmap_overlay),
            ("YOLO", boxed),
        ):
            panel = cv2.resize(
                panel,
                (panel_width, panel_height),
                interpolation=cv2.INTER_AREA,
            )
            label_scale = max(0.45, panel_width / 900)
            label_thickness = max(1, round(label_scale * 2))
            (label_width, text_height), _ = cv2.getTextSize(
                title,
                cv2.FONT_HERSHEY_SIMPLEX,
                label_scale,
                label_thickness,
            )
            label_height = text_height + 12
            cv2.rectangle(
                panel,
                (0, 0),
                (label_width + 12, label_height),
                (0, 0, 0),
                -1,
            )
            cv2.putText(
                panel,
                title,
                (6, label_height - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                label_scale,
                (255, 255, 255),
                label_thickness,
                cv2.LINE_AA,
            )
            panels.append(panel)
        comparison = cv2.hconcat(panels)

        # 异常先保存到待确认目录，收到停机或复机命令后再分类归档。
        pending_date_dir = self.pending_dir / captured_at.strftime("%Y-%m-%d")
        pending_date_dir.mkdir(parents=True, exist_ok=True)
        timestamp = captured_at.strftime("%Y%m%d_%H%M%S_%f")
        original_path = pending_date_dir / f"detection_{timestamp}_original.jpg"
        result_path = pending_date_dir / f"detection_{timestamp}_result.jpg"
        upload_path = pending_date_dir / f"detection_{timestamp}_yolo.jpg"

        upload_width = min(960, image_width)
        upload_height = round(image_height * upload_width / image_width)
        upload_image = cv2.resize(
            boxed,
            (upload_width, upload_height),
            interpolation=cv2.INTER_AREA,
        )

        # 三张文件必须都写成功，否则上报会拿到不完整的异常证据。
        if not cv2.imwrite(str(original_path), original_image):
            raise RuntimeError(f"异常原图保存失败: {original_path}")
        if not cv2.imwrite(str(result_path), comparison):
            raise RuntimeError(f"异常三联图保存失败: {result_path}")
        if not cv2.imwrite(
            str(upload_path),
            upload_image,
            [cv2.IMWRITE_JPEG_QUALITY, 75],
        ):
            raise RuntimeError(f"异常 YOLO 上传图保存失败: {upload_path}")
        logger.info(
            "异常图片已保存: original=%s result=%s upload=%s",
            original_path,
            result_path,
            upload_path,
        )
        return original_path, result_path, upload_path, (left, top, right, bottom)

    def close(self):
        # 停机或切换学习时释放摄像头和 BPU 常驻进程。
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.extractor is not None:
            self.extractor.close()
            self.extractor = None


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


def main():
    # 手动单帧检测冒烟入口：模型和数据都在仓库根
    repo_root = Path(__file__).resolve().parents[1]
    detector = VisionDetector(
        bank=repo_root / "models" / "current_memory_bank.npz",
        pending_dir=repo_root / "data" / "anomaly" / "待确认",
    )
    detector.load()
    detector.open()
    try:
        result = detector.detect_once()
        logger.info("PatchCore detection: %s", result)
    finally:
        detector.close()


if __name__ == "__main__":
    main()
