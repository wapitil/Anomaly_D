"""检测插槽：出发到到达之间，按固定周期判一帧。

只描述"检测这一趟怎么跑"，节奏和阶段由 dispatch.py 负责：
- build()    加载 normal bank、启动 BPU、开相机；bank 不存在时返回 False；
- on_event() 车离开出发位开始本趟，到停车位结束本趟；
- decide()   每 0.5s 一次 detect_once，异常时返回结论并暂停本趟等裁决；
- resume()   复机后恢复被异常暂停的本趟；
- close()    释放相机和 BPU 常驻进程。
"""

import logging
from pathlib import Path

from vision.detector import VisionDetector, save_low_fabric_images

logger = logging.getLogger(__name__)


class InspectSlot:
    name = "检测"

    def __init__(self, bank_path, data_dir):
        self.bank_path = Path(bank_path)
        self.data_dir = Path(data_dir)
        self.detector = None
        self.trip_active = False
        self.paused = False

    def build(self):
        """加载模型并打开相机；normal bank 不存在时返回 False。"""
        if not self.bank_path.exists():
            return False

        detector = VisionDetector(
            bank=self.bank_path,
            pending_dir=self.data_dir / "anomaly" / "待确认",
        )
        detector.load()
        detector.open()
        self.detector = detector
        return True

    def on_event(self, event):
        if event == "出发":
            if self.paused:
                logger.warning("本趟检测已暂停，忽略这次出发，等待复机命令")
                return False
            self.trip_active = True
            logger.info("车已出发，开始本趟正式检测")

        elif event == "到达" and self.trip_active:
            self.trip_active = False
            logger.info("车已到停车位，本趟正式检测结束")

        return False  # 检测插槽永远自己不会"干完"

    def active(self):
        """推理线程只在趟内且未暂停时驱动 decide。"""
        return self.trip_active and not self.paused

    def decide(self):
        """执行一次检测。返回异常结论（交给主循环上报），正常返回 None。"""
        result = self.detector.detect_once()
        status = result["status"]

        if status == "skipped":
            # ! 测试保存功能，不需要时可直接注释下一行。
            save_low_fabric_images(result, self.data_dir / "anomaly")
            logger.info(
                "当前画面有效布面不足，跳过异常检测: mode=%s",
                result["fabric_mode"],
            )
            return None

        if status == "anomaly":
            # 第一次异常后暂停本趟，等主循环收到停机或复机命令再恢复。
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

    def resume(self):
        if self.paused:
            self.paused = False
            logger.info("复机：恢复本趟检测")

    def close(self):
        if self.detector is not None:
            self.detector.close()
            self.detector = None
