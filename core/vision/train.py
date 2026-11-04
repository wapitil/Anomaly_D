import logging
import time
from pathlib import Path
from statistics import median

import cv2

from core.vision.fabric import (
    DEFAULT_COLOR_THRESHOLD,
    DEFAULT_FABRIC_POINTS,
    choose_fabric_reference_colors,
    estimate_color_threshold,
    find_fabric_mask,
    make_output_pair,
    sample_fabric_colors,
)
from core.vision.patchcore import PATCH_COUNT, make_valid_patch_grid

logger = logging.getLogger(__name__)
CAPTURE_INTERVAL = 0.5


def configure_camera(cap):
    "配置摄像头参数"
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 60)


def open_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("摄像头打开失败")

    configure_camera(cap)
    return cap


class NormalSampleRecorder:
    def __init__(
        self,
        image_dir,
        inspection_dir,
        learning_trips=2,
        output_size=(320, 180),
        fabric_points=DEFAULT_FABRIC_POINTS,
        color_threshold=DEFAULT_COLOR_THRESHOLD,
        safety_margin=0,
        start_delay_seconds=11,
        calibration_frames=5,
        minimum_fabric_ratio=0.80,
        minimum_valid_patches=40,
    ):
        self.image_dir = Path(image_dir)
        self.inspection_dir = Path(inspection_dir)
        self.learning_trips = learning_trips
        self.output_size = output_size
        self.fabric_points = tuple(fabric_points)
        self.initial_color_threshold = color_threshold
        self.color_threshold = color_threshold
        self.safety_margin = safety_margin
        self.start_delay_seconds = start_delay_seconds
        self.calibration_frames = calibration_frames
        self.minimum_fabric_ratio = minimum_fabric_ratio
        self.minimum_valid_patches = minimum_valid_patches
        self.is_recording = False
        self.saved_count = 0
        self.completed_trips = 0
        self.current_frame_count = 0
        self._cap = None
        self._recording_starts_at = None
        self._color_threshold_calibrated = False
        self._color_threshold_samples = []
        self._fabric_color_samples = []
        self.fabric_colors = None

    def prepare_learning(self):
        """清空上次图片，提前打开并预热本次学习使用的摄像头。"""
        self.close()
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.mask_dir = self.image_dir / "masks"
        self.mask_dir.mkdir(parents=True, exist_ok=True)
        self.inspection_dir.mkdir(parents=True, exist_ok=True)

        for image_path in self.image_dir.glob("normal_*.png"):
            image_path.unlink()
        for mask_path in self.mask_dir.glob("normal_*.png"):
            mask_path.unlink()
        for image_path in self.inspection_dir.glob("trip_*/*.png"):
            image_path.unlink()

        self.saved_count = 0
        self.completed_trips = 0
        self.current_frame_count = 0
        self.color_threshold = self.initial_color_threshold
        self._recording_starts_at = None
        self._color_threshold_calibrated = False
        self._color_threshold_samples = []
        self._fabric_color_samples = []
        self.fabric_colors = None
        self._cap = open_camera()

        # 摄像头在开始限位触发前预热，首帧延迟不会改变学习帧号。
        for _ in range(5):
            self._cap.read()
        logger.info("正常学习目录已准备: %s", self.image_dir)

    def start_recording(self):
        """开始限位触发后，从第 0 帧开始记录本趟。"""
        if self.is_recording:
            return

        self.current_frame_count = 0
        self.is_recording = True
        self._recording_starts_at = time.monotonic() + self.start_delay_seconds
        logger.info(
            "第 %d/%d 趟将在 %.1f 秒后开始学习",
            self.completed_trips + 1,
            self.learning_trips,
            self.start_delay_seconds,
        )

    def finish_trip(self):
        """停止限位触发后结束本趟，并保存这一趟的完整布面判断结果。"""
        self.is_recording = False
        self._recording_starts_at = None

        if self.current_frame_count == 0:
            self.color_threshold = self.initial_color_threshold
            self._color_threshold_calibrated = False
            self._color_threshold_samples = []
            self._fabric_color_samples = []
            self.fabric_colors = None
            logger.warning("本趟在等待或标定期间结束，没有计入学习趟数")
            return False

        self.completed_trips += 1
        logger.info(
            "第 %d/%d 趟学习完成: frames=%d",
            self.completed_trips,
            self.learning_trips,
            self.current_frame_count,
        )
        return True

    def is_complete(self):
        return self.completed_trips >= self.learning_trips

    def close(self):
        self.is_recording = False
        self._recording_starts_at = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def capture_once(self):
        """固定周期到达时拍一张，处理结束后主循环继续接收限位事件。"""
        if time.monotonic() < self._recording_starts_at:
            self._cap.grab()
            return

        ok, frame = self._cap.read()
        if not ok:
            raise RuntimeError("摄像头读取画面失败")

        if not self._color_threshold_calibrated:
            threshold = estimate_color_threshold(
                frame, self.fabric_points, detection_size=self.output_size
            )
            self._color_threshold_samples.append(threshold)
            self._fabric_color_samples.extend(
                sample_fabric_colors(frame, self.fabric_points, self.output_size)
            )
            logger.info(
                "正在自动标定布面色差: %d/%d，本帧 %.2f",
                len(self._color_threshold_samples),
                self.calibration_frames,
                threshold,
            )
            if len(self._color_threshold_samples) >= self.calibration_frames:
                self.color_threshold = float(median(self._color_threshold_samples))
                self.fabric_colors = choose_fabric_reference_colors(
                    self._fabric_color_samples,
                    self.color_threshold,
                )
                self._color_threshold_calibrated = True
                logger.info(
                    "布面颜色和色差阈值标定完成: threshold=%.2f reference=%s，"
                    "下一帧开始保存正常样本",
                    self.color_threshold,
                    self.fabric_colors.round(1).tolist(),
                )
            return

        self._save_frame(frame)

    def _save_frame(self, frame):
        image, fabric_mask, mode, fabric_ratio, border_ratio = find_fabric_mask(
            frame,
            self.fabric_points,
            self.color_threshold,
            detection_size=self.output_size,
            safety_margin=self.safety_margin,
            reference_colors=self.fabric_colors,
        )

        trip_number = self.completed_trips + 1
        frame_index = self.current_frame_count
        self.current_frame_count += 1

        _, model_mask = make_output_pair(image.copy(), fabric_mask)
        valid_grid = make_valid_patch_grid(model_mask)
        valid_count = int(valid_grid.sum())
        final_fabric_ratio = cv2.countNonZero(model_mask) / model_mask.size
        if (
            final_fabric_ratio < self.minimum_fabric_ratio
            or valid_count < self.minimum_valid_patches
        ):
            logger.info(
                "学习帧 %d 布面太少，舍弃: mode=%s color_fabric=%.1f%% "
                "final_fabric=%.1f%% border=%.1f%% valid_patches=%d/%d",
                frame_index,
                mode,
                fabric_ratio * 100,
                final_fabric_ratio * 100,
                border_ratio * 100,
                valid_count,
                PATCH_COUNT,
            )
            return

        trip_dir = self.inspection_dir / f"trip_{trip_number:02d}"
        trip_dir.mkdir(parents=True, exist_ok=True)
        inspection_path = trip_dir / f"frame_{frame_index:04d}_{mode}.png"
        if not cv2.imwrite(str(inspection_path), image):
            raise RuntimeError(f"学习检查图片保存失败: {inspection_path}")

        image_path = self.image_dir / f"normal_{self.saved_count:04d}.png"
        mask_path = self.mask_dir / image_path.name
        if not cv2.imwrite(str(image_path), image):
            raise RuntimeError(f"正常样本保存失败: {image_path}")
        if not cv2.imwrite(str(mask_path), model_mask):
            raise RuntimeError(f"正常样本 mask 保存失败: {mask_path}")
        self.saved_count += 1
        logger.info(
            "已保存布面样本: %d final_fabric=%.1f%% valid_patches=%d/%d",
            self.saved_count,
            final_fabric_ratio * 100,
            valid_count,
            PATCH_COUNT,
        )
