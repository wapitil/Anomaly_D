"""检测模式：持有 VisionDetector，在限位区间内按固定周期检测一帧。

本模块只描述"检测这一趟怎么跑"，线程调度由 worker.py 负责：
- open()       加载 normal bank、启动 BPU、打开相机（bank 不存在时返回 False）；
- begin_trip() 开始限位触发后本趟允许取帧；
- tick()       每个 0.5s 周期执行一次 detect_once，异常时返回结果并暂停本趟；
- close()      释放相机和 BPU 常驻进程。
"""
import logging
from pathlib import Path

from core.vision.detect import VisionDetector
from core.vision.image_archive import save_low_fabric_images

logger = logging.getLogger(__name__)


class DetectionMode:
    def __init__(self, bank_path, data_dir):
        self.bank_path = Path(bank_path)
        self.data_dir = Path(data_dir)
        self.detector = None
        self.trip_active = False
        self.paused = False

    def open(self):
        """加载模型并打开相机；normal bank 不存在时返回 False。"""
        if not self.bank_path.exists():
            return False

        detector = VisionDetector(
            memory_bank_path=self.bank_path,
            anomaly_pending_dir=self.data_dir / "anomaly_images" / "待确认",
        )
        detector.load()
        detector.open()
        self.detector = detector
        return True

    def active(self):
        """工作线程只在趟内且未暂停时驱动 tick。"""
        return self.trip_active and not self.paused

    def begin_trip(self):
        if self.paused:
            logger.warning("本趟检测已暂停，忽略开始限位，等待复机命令")
            return
        self.trip_active = True
        logger.info("开始限位触发，开始本趟正式检测")

    def end_trip(self):
        if self.trip_active:
            self.trip_active = False
            logger.info("停止限位触发，本趟正式检测结束")

    def resume(self):
        if self.paused:
            self.paused = False
            logger.info("复机：恢复本趟检测")

    def tick(self):
        """执行一次检测。返回异常结果（交给工作线程通知主线程上报），正常返回 None。"""
        result = self.detector.detect_once()
        status = result["status"]

        if status == "skipped":
            # ! 测试保存功能，不需要时可直接注释下一行。
            save_low_fabric_images(result, self.data_dir / "anomaly_images")
            logger.info(
                "当前画面有效布面不足，跳过异常检测: mode=%s",
                result["fabric_mode"],
            )
            return None

        if status == "anomaly":
            # 第一次异常后暂停本趟，等主线程收到停机或复机命令再恢复。
            self.paused = True
            logger.warning(
                "PatchCore 检测到异常: score=%.6f threshold=%.6f valid_patches=%d",
                result["score"],
                result["threshold"],
                result["valid_patch_count"],
            )
            return result

        logger.info(
            "PatchCore 检测正常: score=%.6f threshold=%.6f valid_patches=%d",
            result["score"],
            result["threshold"],
            result["valid_patch_count"],
        )
        return None

    def close(self):
        if self.detector is not None:
            self.detector.close()
            self.detector = None
