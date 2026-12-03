"""检测任务：出发到到达之间逐帧推理，异常后暂停本趟等待人工裁决。

流水线模式下流水随趟启停：出发时 start_stream，到达或异常暂停时
stop_stream，避免空闲期空转 BPU。串行模式下这些调用都是空操作。
"""

import logging

import uplink

from task_detection.base import Task
from task_detection.detector import EfficientADDetector

logger = logging.getLogger(__name__)


class InspectTask(Task):
    name = "检测"

    def __init__(self, config, root):
        self.config = config
        self.root = root
        self.detector = None
        self.trip_active = False
        self.paused = False
        self.pending_dir = (
            config.resolve(config["paths"]["data_dir"]) / "anomaly" / "待确认"
        )

    def build(self):
        self.detector = EfficientADDetector(self.config, self.root)
        self.detector.open()
        return True

    def on_event(self, event):
        if event == "出发":
            if self.paused:
                logger.warning("[红外] 本趟已暂停，忽略出发，等待复机")
                return False
            self.detector.start_stream()
            self.trip_active = True
            logger.info("[红外] 车已出发，开始本趟检测")
        elif event == "到达" and self.trip_active:
            self.trip_active = False
            self.detector.stop_stream()
            logger.info("[红外] 车已到达，本趟检测结束")
        return False

    def active(self):
        return self.trip_active and not self.paused

    def decide(self):
        result = self.detector.detect()
        if result["score"] > result["threshold"]:
            self.detector.stop_stream()
            self.detector.save_pending(result, self.pending_dir)
            uplink.post(
                self.config, "anomaly",
                image=result["files"][0], score=result["score"],
            )
            self.paused = True
            logger.debug(
                "检测到异常: score=%.6f threshold=%.2f raw=%.6f peak=%s box=%s "
                "prep=%.1fms infer=%.1fms",
                result["score"],
                result["threshold"],
                result["raw_max"],
                result["peak"],
                result["box"],
                result["prep_ms"],
                result["infer_ms"],
            )
            return result
        return None

    def resume(self):
        if self.paused:
            self.paused = False
            self.detector.start_stream()
            logger.debug("复机：恢复本趟检测")

    def close(self):
        if self.detector is not None:
            self.detector.close()
            self.detector = None
