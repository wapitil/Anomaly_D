import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from vision.fabric import find_fabric_mask, make_output_pair
from vision.bpu import (
    DEFAULT_MODEL_PATH,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    BpuFeatureExtractor,
)
from vision.patchcore import (
    PATCH_COLUMNS,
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
        fabric_points=((1500, 500),),
        color_threshold=24,
        safety_margin=2,
    ):
        self.model_path = Path(model_path)
        self.memory_bank_path = Path(memory_bank_path)
        self.defect_images_dir = Path(defect_images_dir)
        self.fabric_points = tuple(fabric_points)
        self.color_threshold = color_threshold
        self.safety_margin = safety_margin
        self.normal_index = None
        self.threshold = None
        self.extractor = None
        self.cap = None

    def load(self):
        if not self.memory_bank_path.is_file():
            raise RuntimeError(
                f"没有找到 PatchCore normal bank: {self.memory_bank_path}"
            )

        with np.load(self.memory_bank_path) as saved:
            required = {"normal_features", "threshold", "feature_layer"}
            missing = required.difference(saved.files)
            if missing:
                raise RuntimeError(
                    "正常特征文件格式过旧，请重新学习生成 PatchCore normal bank: "
                    + ", ".join(sorted(missing))
                )
            feature_layer = str(saved["feature_layer"])
            if feature_layer != "patchcore_layer2_layer3":
                raise RuntimeError(
                    f"normal bank 不是当前 PatchCore 格式: {feature_layer}"
                )
            normal_features = saved["normal_features"].astype(np.float32)
            self.threshold = float(saved["threshold"])

        self.normal_index = ExactNearestIndex(normal_features)
        self.extractor = BpuFeatureExtractor(model_path=self.model_path)
        self.extractor.start()
        logger.info(
            "PatchCore detector loaded: bank=%s memory=%d threshold=%.6f",
            self.memory_bank_path,
            len(normal_features),
            self.threshold,
        )

    def open(self):
        self.cap = open_camera()

    def detect_once(self):
        if self.cap is None:
            raise RuntimeError("摄像头还没有打开")
        if self.extractor is None or self.normal_index is None:
            raise RuntimeError("PatchCore detector 还没有加载")

        ok, frame_bgr = self.cap.read()
        if not ok or frame_bgr is None:
            raise RuntimeError("摄像头读取画面失败")

        fabric_mask, mode, fabric_ratio, border_ratio = find_fabric_mask(
            frame_bgr,
            self.fabric_points,
            self.color_threshold,
            safety_margin=self.safety_margin,
        )
        model_image, model_mask = make_output_pair(frame_bgr, fabric_mask)
        valid_grid = make_valid_patch_grid(model_mask)
        valid_count = int(valid_grid.sum())
        if valid_count == 0:
            logger.info(
                "当前画面没有可检测布面，跳过: mode=%s fabric_ratio=%.1f%%",
                mode,
                fabric_ratio * 100,
            )
            return {
                "skipped": True,
                "is_anomaly": False,
                "score": None,
                "threshold": self.threshold,
                "fabric_mode": mode,
                "valid_patch_count": 0,
                "image_path": "",
                "defects": [],
            }

        layer2, layer3 = self.extractor.extract(model_image)
        patches = make_patch_embeddings(layer2, layer3)
        valid_patches = patches[valid_grid.reshape(-1)]
        distances, _ = self.normal_index.search(valid_patches)
        score = float(distances.max())
        is_anomaly = score > self.threshold
        image_path = ""
        defects = []

        if is_anomaly:
            image_path = str(
                self._save_anomaly_image(model_image, valid_grid, distances)
            )
            defects = [
                {
                    "type": DEFECT_NAME,
                    "score": score,
                    "threshold": self.threshold,
                    "valid_patch_count": valid_count,
                }
            ]

        return {
            "skipped": False,
            "is_anomaly": is_anomaly,
            "score": score,
            "threshold": self.threshold,
            "fabric_mode": mode,
            "fabric_ratio": fabric_ratio,
            "border_ratio": border_ratio,
            "valid_patch_count": valid_count,
            "image_path": image_path,
            "defects": defects,
        }

    def _save_anomaly_image(self, image, valid_grid, valid_scores):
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

        visible_scores = anomaly_map[valid_pixels]
        low = float(np.percentile(visible_scores, 5))
        high = max(float(np.percentile(visible_scores, 99)), low + 1e-6)
        visible = np.clip((anomaly_map - low) / (high - low), 0.0, 1.0)
        heatmap = cv2.applyColorMap((visible * 255).astype(np.uint8), cv2.COLORMAP_JET)
        colored = cv2.addWeighted(image, 0.55, heatmap, 0.45, 0)
        overlay = image.copy()
        overlay[valid_pixels] = colored[valid_pixels]

        self.defect_images_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_path = self.defect_images_dir / f"patchcore_{timestamp}.jpg"
        if not cv2.imwrite(str(output_path), overlay):
            raise RuntimeError(f"异常热力图保存失败: {output_path}")
        return output_path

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
