"""一帧怎么判异常：整帧缩放喂 BPU，全部 patch 与正常库比距离。

布面分割已删除（历史方案见 backup/fabric_mask/roi.py），所以没有
skipped 状态：画面整帧参与评分，分数超阈值即异常。
异常图归档函数（save_anomaly_images）也在这里。
"""

import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from vision.camera import open_camera
from vision.learn import PATCH_COLUMNS, PATCH_ROWS, Nearest, fuse
from vision.model import (
    DEFAULT_MODEL_PATH,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    BpuFeatureExtractor,
    prep_frame,
)

logger = logging.getLogger(__name__)


def _anomaly_box(patch_distances):
    """把 patch 距离还原成异常图，框出最可疑区域。

    返回 (320x180 坐标框, 归一化分数图)；框已含 4px 外扩边距。
    """
    score_grid = patch_distances.reshape(PATCH_ROWS, PATCH_COLUMNS)

    anomaly_map = cv2.resize(
        score_grid,
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )
    anomaly_map = cv2.GaussianBlur(anomaly_map, (0, 0), sigmaX=4, sigmaY=4)

    low = float(np.percentile(anomaly_map, 5))
    high = max(float(np.percentile(anomaly_map, 99)), low + 1e-6)
    scores = np.clip((anomaly_map - low) / (high - low), 0.0, 1.0)

    red_mask = np.zeros(anomaly_map.shape, dtype=np.uint8)
    red_mask[scores >= 0.75] = 255
    red_mask = cv2.morphologyEx(
        red_mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
    )

    contours, _ = cv2.findContours(
        red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = [c for c in contours if cv2.contourArea(c) >= 12]

    # 优先用连通区域框选；没有明显区域时退回到最高分 patch。
    if contours:
        x, y, width, height = cv2.boundingRect(max(contours, key=cv2.contourArea))
        left, top = x, y
        right, bottom = x + width - 1, y + height - 1
    else:
        row, column = np.unravel_index(np.argmax(score_grid), score_grid.shape)
        left = round(column * IMAGE_WIDTH / PATCH_COLUMNS)
        top = round(row * IMAGE_HEIGHT / PATCH_ROWS)
        right = round((column + 1) * IMAGE_WIDTH / PATCH_COLUMNS) - 1
        bottom = round((row + 1) * IMAGE_HEIGHT / PATCH_ROWS) - 1

    box = (
        max(0, left - 4),
        max(0, top - 4),
        min(IMAGE_WIDTH - 1, right + 4),
        min(IMAGE_HEIGHT - 1, bottom + 4),
    )
    return box, scores


class VisionDetector:
    def __init__(self, bank, pending_dir, model_path=DEFAULT_MODEL_PATH):
        self.bank = Path(bank)
        self.pending_dir = Path(pending_dir)
        self.model_path = Path(model_path)
        # 阈值以 bank 文件为唯一来源，load() 之前保持未加载。
        self.nearest = None
        self.threshold = None
        self.extractor = None
        self.cap = None

    def load(self):
        # bank 文件不存在直接报错；缺字段由 np.load 抛 KeyError 兜底。
        if not self.bank.is_file():
            raise RuntimeError(f"没有找到 normal bank: {self.bank}")
        with np.load(self.bank) as saved:
            features = saved["normal_features"].astype(np.float32)
            self.threshold = float(saved["threshold"])

        self.nearest = Nearest(features)

        # 启动常驻 BPU 特征提取进程，正式检测时重复使用。
        self.extractor = BpuFeatureExtractor(model_path=self.model_path)
        self.extractor.start()
        logger.info(
            "detector 已加载: bank=%s memory=%d threshold=%.6f",
            self.bank,
            len(features),
            self.threshold,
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
        """对给定的一帧做完整检测。

        生产走 detect_once（摄像头取帧）；测试脚本用视频/图片帧直接调这里。
        """
        if self.extractor is None or self.nearest is None:
            raise RuntimeError("detector 还没有加载")

        image = prep_frame(frame_bgr)

        # 全部 patch 提特征，与正常库比最近邻距离。
        layer2, layer3 = self.extractor.extract(image)
        patches = fuse(layer2, layer3)
        distances, _ = self.nearest.search(patches)
        score = float(distances.max())

        if score > self.threshold:
            captured_at = datetime.now()
            paths, box = self._save_images(frame_bgr, distances, captured_at)
            original_path, result_path, upload_path = paths
            return {
                "status": "anomaly",
                "score": score,
                "threshold": self.threshold,
                "anomaly_box": list(box),
                "detected_at": captured_at,
                "original_image_path": str(original_path),
                "result_image_path": str(result_path),
                "upload_image_path": str(upload_path),
            }

        return {
            "status": "normal",
            "score": score,
            "threshold": self.threshold,
            "anomaly_box": None,
            "detected_at": None,
            "original_image_path": "",
            "result_image_path": "",
            "upload_image_path": "",
        }

    def _save_images(self, original_image, patch_distances, captured_at):
        """异常时保存三张图，返回 (三张图路径, 原图坐标框)。"""
        box, scores = _anomaly_box(patch_distances)

        # 框选坐标从 320x180 换回摄像头原图尺寸。
        image_height, image_width = original_image.shape[:2]
        scale_x = image_width / IMAGE_WIDTH
        scale_y = image_height / IMAGE_HEIGHT
        left = round(box[0] * scale_x)
        top = round(box[1] * scale_y)
        right = round((box[2] + 1) * scale_x) - 1
        bottom = round((box[3] + 1) * scale_y) - 1
        box_original = (left, top, right, bottom)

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
            (scores * 255).astype(np.uint8), cv2.COLORMAP_JET
        )
        heatmap_bgr = cv2.resize(
            heatmap_bgr,
            (image_width, image_height),
            interpolation=cv2.INTER_LINEAR,
        )
        heatmap_overlay = cv2.addWeighted(
            original_image, 0.55, heatmap_bgr, 0.45, 0
        )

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
        return (
            (original_path, result_path, upload_path),
            box_original,
        )

    def close(self):
        # 停机或切换学习时释放摄像头和 BPU 常驻进程。
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.extractor is not None:
            self.extractor.close()
            self.extractor = None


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
        bank=repo_root / "models" / "cur_feat.npz",
        pending_dir=repo_root / "data" / "anomaly" / "待确认",
    )
    detector.load()
    detector.open()
    try:
        result = detector.detect_once()
        logger.info("detection: %s", result)
    finally:
        detector.close()


if __name__ == "__main__":
    main()
