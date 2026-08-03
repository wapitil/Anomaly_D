import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from vision.bpu import (
    DEFAULT_MODEL_PATH,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    BpuFeatureExtractor,
)
from vision.fabric import (
    DEFAULT_COLOR_THRESHOLD,
    DEFAULT_FABRIC_POINTS,
    find_fabric_mask,
    make_output_pair,
)
from vision.patchcore import (
    PATCH_COLUMNS,
    PATCH_COUNT,
    PATCH_ROWS,
    ExactNearestIndex,
    make_patch_embeddings,
    make_valid_patch_grid,
)
from vision.train import open_camera

logger = logging.getLogger(__name__)
DEFECT_NAME = "布面异常"


class VisionDetector:
    def __init__(
        self,
        memory_bank_path,
        defect_images_dir,
        model_path=DEFAULT_MODEL_PATH,
        fabric_points=DEFAULT_FABRIC_POINTS,
        color_threshold=DEFAULT_COLOR_THRESHOLD,
        safety_margin=0,
        minimum_fabric_ratio=0.80,
        minimum_valid_patches=40,
    ):
        self.model_path = Path(model_path)
        self.memory_bank_path = Path(memory_bank_path)
        self.defect_images_dir = Path(defect_images_dir)
        self.fabric_points = tuple(fabric_points)
        self.color_threshold = color_threshold
        self.fabric_colors = None
        self.safety_margin = safety_margin
        self.minimum_fabric_ratio = minimum_fabric_ratio
        self.minimum_valid_patches = minimum_valid_patches
        self.normal_index = None
        self.threshold = None
        self.extractor = None
        self.cap = None

    def load(self):
        if not self.memory_bank_path.is_file():
            raise RuntimeError(
                f"没有找到 PatchCore normal bank: {self.memory_bank_path}"
            )
        # 加载 normal bank
        with np.load(self.memory_bank_path) as saved:
            required = {
                "normal_features",
                "threshold",
                "color_threshold",
                "feature_layer",
                "input_preprocessing",
                "fabric_colors",
            }
            missing = required.difference(saved.files)
            # 检查 bank 的基本格式
            if missing:
                raise RuntimeError(
                    "当前normal bank 格式不符合，请重新学习生成 PatchCore normal bank: "
                    + ", ".join(sorted(missing))
                )
            feature_layer = str(saved["feature_layer"])
            if feature_layer != "patchcore_layer2_layer3":
                raise RuntimeError(
                    f"normal bank 不是当前 PatchCore 格式: {feature_layer}"
                )
            input_preprocessing = str(saved["input_preprocessing"])
            if input_preprocessing != "fabric_context_v1":
                raise RuntimeError(
                    "normal bank 不是当前布面边界处理格式，请重新学习"
                )
            # 把正常特征统一为float32 格式
            normal_features = saved["normal_features"].astype(np.float32)
            self.threshold = float(saved["threshold"])
            self.color_threshold = float(saved["color_threshold"])
            self.fabric_colors = saved["fabric_colors"].astype(np.float32)

        # 寻找最近邻的初始化
        self.normal_index = ExactNearestIndex(normal_features)

        # BPU 特征提取的初始化
        self.extractor = BpuFeatureExtractor(model_path=self.model_path)
        self.extractor.start()
        logger.info(
            "PatchCore detector loaded: bank=%s memory=%d threshold=%.6f "
            "color_threshold=%.2f",
            self.memory_bank_path,
            len(normal_features),
            self.threshold,
            self.color_threshold,
        )

    def open(self):
        self.cap = open_camera()

        # 检测器在开始限位触发前已经完成摄像头预热。
        for _ in range(5):
            self.cap.read()

    def detect_once(self):
        if self.cap is None:
            raise RuntimeError("摄像头还没有打开")
        if self.extractor is None or self.normal_index is None:
            raise RuntimeError("PatchCore detector 还没有加载")

        ok, frame_bgr = self.cap.read()
        if not ok or frame_bgr is None:
            raise RuntimeError("摄像头读取画面失败")

        # 每张画面都重新判断布面，不依赖机器速度和学习时的帧号。
        small, fabric_mask, mode, fabric_ratio, _ = find_fabric_mask(
            frame_bgr,
            self.fabric_points,
            self.color_threshold,
            safety_margin=self.safety_margin,
            reference_colors=self.fabric_colors,
        )

        # 模型输入为布面边界生成有限上下文，异常原图仍使用摄像头完整画面。
        model_image, model_mask = make_output_pair(small, fabric_mask)

        # 有效patch
        valid_grid = make_valid_patch_grid(model_mask)
        valid_count = int(valid_grid.sum())
        final_fabric_ratio = cv2.countNonZero(model_mask) / model_mask.size
        if (
            final_fabric_ratio < self.minimum_fabric_ratio
            or valid_count < self.minimum_valid_patches
        ):
            logger.info(
                "当前画面布面太少，跳过: mode=%s color_fabric=%.1f%% "
                "final_fabric=%.1f%% valid_patches=%d/%d",
                mode,
                fabric_ratio * 100,
                final_fabric_ratio * 100,
                valid_count,
                PATCH_COUNT,
            )
            return {
                "status": "skipped",
                "fabric_mode": mode,
                "final_fabric_ratio": final_fabric_ratio,
                "valid_patch_count": valid_count,
            }

        # 对一张图片进行layer2 layer3 的特征提取
        layer2, layer3 = self.extractor.extract(model_image)

        patches = make_patch_embeddings(layer2, layer3)

        # reshape(-1) 自动计算这一维应该有多长，把所有元素展开成一维
        # valid_grid.shape(920,) 然后就可以只保留有效区域的特征
        valid_patches = patches[valid_grid.reshape(-1)]

        # 每个 patch 到正常库的最小距离
        distances, _ = self.normal_index.search(valid_patches)

        # 取整张图中最大的 patch 距离作为图片分数
        score = float(distances.max())

        # 大于normak bank 设定的阈值的就认为是异常
        is_anomaly = score > self.threshold
        image_path = ""
        original_image_path = ""
        result_image_path = ""

        if is_anomaly:
            original_path, result_path, yolo_path = self._save_detection_images(
                frame_bgr,
                valid_grid,
                distances,
            )
            image_path = str(yolo_path)
            original_image_path = str(original_path)
            result_image_path = str(result_path)

        return {
            "status": "anomaly" if is_anomaly else "normal",
            "score": score,
            "threshold": self.threshold,
            "valid_patch_count": valid_count,
            "final_fabric_ratio": final_fabric_ratio,
            "image_path": image_path,
            "original_image_path": original_image_path,
            "result_image_path": result_image_path,
        }

    def _save_detection_images(self, original_image, valid_grid, valid_scores):
        score_grid = np.full((PATCH_ROWS, PATCH_COLUMNS), np.nan, dtype=np.float32)
        score_grid[valid_grid] = valid_scores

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

        visible_scores = anomaly_map[valid_pixels]
        low = float(np.percentile(visible_scores, 5))
        high = max(float(np.percentile(visible_scores, 99)), low + 1e-6)
        visible = np.clip((anomaly_map - low) / (high - low), 0.0, 1.0)

        red_mask = np.zeros(anomaly_map.shape, dtype=np.uint8)
        red_mask[np.isfinite(anomaly_map) & (visible >= 0.75)] = 255
        kernel = np.ones((5, 5), dtype=np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(
            red_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        contours = [contour for contour in contours if cv2.contourArea(contour) >= 12]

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

        image_height, image_width = original_image.shape[:2]
        scale_x = image_width / IMAGE_WIDTH
        scale_y = image_height / IMAGE_HEIGHT
        left = round(left * scale_x)
        top = round(top * scale_y)
        right = round((right + 1) * scale_x) - 1
        bottom = round((bottom + 1) * scale_y) - 1

        result = original_image.copy()
        line_width = max(2, round(2 * scale_x))
        cv2.rectangle(
            result,
            (left, top),
            (right, bottom),
            (35, 65, 245),
            line_width,
            cv2.LINE_AA,
        )

        heatmap_colors = cv2.applyColorMap(
            (np.nan_to_num(visible, nan=0.0) * 255).astype(np.uint8),
            cv2.COLORMAP_JET,
        )
        heatmap_colors = cv2.resize(
            heatmap_colors,
            (image_width, image_height),
            interpolation=cv2.INTER_LINEAR,
        )
        heatmap_valid = cv2.resize(
            valid_pixels.astype(np.uint8),
            (image_width, image_height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        heatmap_result = original_image.copy()
        blended = cv2.addWeighted(
            original_image,
            0.55,
            heatmap_colors,
            0.45,
            0,
        )
        heatmap_result[heatmap_valid] = blended[heatmap_valid]

        panel_width = min(640, image_width)
        panel_height = round(image_height * panel_width / image_width)
        panels = []
        for title, panel in (
            ("ORIGINAL", original_image),
            ("HEATMAP", heatmap_result),
            ("YOLO", result),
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

        self.defect_images_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        original_path = self.defect_images_dir / f"detection_{timestamp}_original.jpg"
        result_path = self.defect_images_dir / f"detection_{timestamp}_result.jpg"
        yolo_path = self.defect_images_dir / f"detection_{timestamp}_yolo.jpg"

        upload_width = min(960, image_width)
        upload_height = round(image_height * upload_width / image_width)
        upload_yolo = cv2.resize(
            result,
            (upload_width, upload_height),
            interpolation=cv2.INTER_AREA,
        )

        if not cv2.imwrite(str(original_path), original_image):
            raise RuntimeError(f"异常原图保存失败: {original_path}")
        if not cv2.imwrite(str(result_path), comparison):
            raise RuntimeError(f"异常三联图保存失败: {result_path}")
        if not cv2.imwrite(
            str(yolo_path),
            upload_yolo,
            [cv2.IMWRITE_JPEG_QUALITY, 75],
        ):
            raise RuntimeError(f"异常 YOLO 上传图保存失败: {yolo_path}")
        logger.info(
            "异常图片已保存: original=%s result=%s upload_yolo=%s",
            original_path,
            result_path,
            yolo_path,
        )
        return original_path, result_path, yolo_path

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.extractor is not None:
            self.extractor.close()
            self.extractor = None


def main():
    project_dir = Path(__file__).resolve().parents[1]
    detector = VisionDetector(
        memory_bank_path=project_dir / "models" / "current_memory_bank.npz",
        defect_images_dir=project_dir / "data" / "defect_images",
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
