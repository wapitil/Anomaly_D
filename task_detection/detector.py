"""EfficientAD 检测器：组合 BPU 驱动、相机和 CPU 后处理。

一帧一结论：相机帧 → 640x360 NV12 → BIN 三特征 → 异常图/分数。
推理与后处理实现在 deploy.device_bpu 和 task_detection，
本类只做装配、时序和留证调用；相机只由该类持有。
"""

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from deploy.device_camera import open_camera
from task_detection import archive
from task_detection.postprocess import (
    HEIGHT,
    WIDTH,
    anomaly_box,
    apply_mask,
    load_constants,
    make_map,
    raw_threshold,
    to_score,
)
from deploy.device_bpu import RESIZE_MODES, EfficientADBpu, bgr_to_nv12

logger = logging.getLogger(__name__)


class EfficientADDetector:
    """一帧一结论的 BIN 检测器；相机只由该类持有。"""

    def __init__(self, config, root):
        model_cfg = config["model"]
        detect_cfg = config["detect"]
        self.config = config
        self.model_path = config.resolve(model_cfg["bin"])
        self.constants_path = config.resolve(model_cfg["constants"])
        self.threshold = float(detect_cfg.get("threshold", 0.55))
        self.resize_mode = detect_cfg.get("resize", "linear")
        self.nv12_mode = detect_cfg.get("nv12_mode", "original")
        self.mask = detect_cfg.get("mask", {})
        if self.resize_mode not in RESIZE_MODES:
            raise ValueError(f"unknown resize mode: {self.resize_mode}")
        self.bpu = None
        self.constants = None
        self.stream = None
        self.preset = None
        self.last_sequence = 0

    def open(self):
        self.bpu = EfficientADBpu(self.model_path)
        self.bpu.open()
        self.constants = load_constants(self.constants_path)
        self.stream, self.preset = open_camera(self.config)
        logger.info(
            "EfficientAD 已就绪: model=%s threshold=%.3f preset=%s",
            self.model_path.name,
            self.threshold,
            self.preset,
        )

    def detect(self):
        if self.bpu is None or self.bpu.model is None or self.stream is None:
            raise RuntimeError("EfficientADDetector 未打开")
        sequence, jpeg = self.stream.next_frame(self.last_sequence, timeout=2)
        if jpeg is None:
            raise RuntimeError("相机没有输出 JPEG 帧")
        self.last_sequence = sequence

        prep_start = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("JPEG 解码失败")
        bgr = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=RESIZE_MODES[self.resize_mode])
        nv12 = bgr_to_nv12(bgr, self.nv12_mode)
        prep_ms = (time.perf_counter() - prep_start) * 1000

        features, infer_ms = self.bpu.infer(nv12)

        anomaly_map = apply_mask(make_map(*features, self.constants), self.mask)
        raw_cut = raw_threshold(self.constants, self.threshold)
        raw_max = float(anomaly_map.max())
        score = to_score(raw_max, self.constants)
        y, x = np.unravel_index(np.argmax(anomaly_map), anomaly_map.shape)
        return {
            "score": score,
            "threshold": self.threshold,
            "raw_max": raw_max,
            "anomaly_map": anomaly_map,
            "bgr": bgr,
            "jpeg": jpeg,
            "peak": (int(x), int(y)),
            "box": anomaly_box(anomaly_map, raw_cut),
            "raw_cut": raw_cut,
            "prep_ms": prep_ms,
            "infer_ms": infer_ms,
            "files": [],
        }

    def save_pending(self, result, pending_dir):
        archive.save_pending(result, pending_dir)

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream = None
            self.bpu = None
            logger.info("相机已释放")
