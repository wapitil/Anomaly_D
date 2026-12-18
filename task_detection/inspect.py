"""检测任务：出发到到达之间逐帧推理，异常后暂停本趟等待人工裁决。

流水线模式下流水随趟启停：出发时 start_stream，到达或异常暂停时
stop_stream，避免空闲期空转 BPU。串行模式下这些调用都是空操作。
"""

import logging
import time
import uuid

from uplink import Preview

from task_detection.archive import append_test_record, archive_result
from task_detection.base import Task
from task_detection.detector import EfficientADDetector

logger = logging.getLogger(__name__)


class InspectTask(Task):
    name = "检测"

    def __init__(self, config, root):
        self.config = config
        self.root = root
        self.detector = None
        self.preview = None
        self.departure = None
        self.deadline = 0.0
        self.trip_active = False
        self.paused = False
        data_dir = config.resolve(config["paths"]["data_dir"])
        self.pending_dir = data_dir / "anomaly" / "待确认"
        self.false_dir = data_dir / "anomaly" / "误报"
        test_cfg = config.get("detect", {}).get("test_mode", {})
        self.test_mode = bool(test_cfg.get("enabled", False))
        self.threshold = float(config.get("detect", {}).get("threshold", 0.5))
        self.sample_interval = float(test_cfg.get("sample_interval", 1.0))
        self.report_interval = float(test_cfg.get("report_interval", 60.0))
        self.last_sample_at = 0.0
        self.last_report_at = 0.0
        self.frame_count = 0
        self.hit_count = 0
        self.saved_count = 0
        self.max_score = 0.0

    def build(self):
        self.detector = EfficientADDetector(self.config, self.root)
        self.detector.open()
        if not self.test_mode:
            self.preview = Preview(self.config)
        if self.test_mode:
            logger.info(
                "[测试] 采集已启动：阈值 %.2f，异常只留图片，不停车、不报警、不上报",
                self.threshold,
            )
        else:
            logger.info("[检测] 检测已就绪")
        logger.info("[检测] 等待车辆出发")
        return True

    def on_event(self, event):
        if event == "出发":
            if self.paused:
                logger.warning("[检测] 本趟已暂停，忽略出发，等待复机")
                return False
            self.detector.start_stream()
            self.trip_active = True
            if self.preview:
                self.preview.reset(self.departure if self.departure is not None else time.monotonic())
                self.departure = None
            self.frame_count = 0
            self.hit_count = 0
            self.saved_count = 0
            self.max_score = 0.0
            self.last_sample_at = 0.0
            self.last_report_at = time.monotonic()
            logger.info("[检测] 车辆出发，开始检测")
        elif event == "到达" and self.trip_active:
            self.trip_active = False
            if self.preview:
                self.preview.reset()
            self.detector.stop_stream()
            logger.info(
                "[检测] 本趟窗口结束：检测 %d 帧，异常 %d 次，保存 %d 张，最高分 %.3f",
                self.frame_count, self.hit_count, self.saved_count, self.max_score,
            )
        return False

    def active(self):
        return self.trip_active and not self.paused

    def decide(self):
        result = self.detector.detect()
        if time.monotonic() >= self.deadline:
            return None
        self.frame_count += 1
        self.max_score = max(self.max_score, result["score"])
        is_anomaly = result["score"] > result["threshold"]
        if is_anomaly:
            self.hit_count += 1

        if self.test_mode:
            now = time.monotonic()
            if is_anomaly and now - self.last_sample_at >= self.sample_interval:
                self.detector.save_pending(result, self.pending_dir)
                archive_result(result, self.false_dir)
                append_test_record(result, self.false_dir)
                self.last_sample_at = now
                self.saved_count += 1
                logger.info(
                    "[采集] 发现异常：分数 %.3f，已保存第 %d 张",
                    result["score"], self.saved_count,
                )
            if now - self.last_report_at >= self.report_interval:
                logger.info(
                    "[检测] 运行中：已检测 %d 帧，异常 %d 次，保存 %d 张，最高分 %.3f",
                    self.frame_count, self.hit_count, self.saved_count, self.max_score,
                )
                self.last_report_at = now
            return None

        if is_anomaly:
            now = time.monotonic()
            result.update(event_id=uuid.uuid4().hex, opened=now)
            self.paused = True
            if self.preview:
                self.preview.reset()
            self.detector.stop_stream()
            return result
        if self.preview:
            self.preview.offer(result)
        return None

    def report(self, result):
        try:
            self.detector.save_pending(result, self.pending_dir)
        except Exception as exc:
            logger.error("[检测] 留证失败：%s", exc)
            return
        result["ready"] = True

    def resume(self):
        if self.paused:
            self.paused = False
            if self.trip_active and time.monotonic() < self.deadline:
                self.detector.start_stream()
                logger.debug("复机：恢复本趟检测")

    def close(self):
        if self.preview:
            self.preview.close()
            self.preview = None
        if self.detector is not None:
            self.detector.close()
            self.detector = None
