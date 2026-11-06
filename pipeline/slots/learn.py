"""学习插槽：出发/到达夹住的整趟行程采正常样本，采完自动建库。

只描述"学习这一趟怎么跑"，节奏和阶段由 dispatch.py 负责：
- build()    归档旧 bank、清空样本目录、提前打开并预热相机；
- on_event() 处理出发/到达事件，两趟全部采完时返回 True；
- decide()   每 0.5s 采一帧（颜色标定由 recorder 内部处理）；
- finish()   用采到的样本重建 normal bank（耗时操作，相机已先释放）；
- close()    释放相机。
"""

import logging
from pathlib import Path

from vision.learn import NormalSampleRecorder, build_normal_bank

logger = logging.getLogger(__name__)


def archive_current_bank(bank):
    """把当前 normal bank 改名归档，为重建腾出位置。"""
    path = Path(bank)
    if not path.exists():
        return
    previous = path.with_name("previous_memory_bank.npz")
    path.replace(previous)
    logger.warning("旧 normal bank 已归档: %s", previous)


class LearnSlot:
    name = "学习"

    def __init__(self, bank_path, data_dir, learning_trips=2):
        self.bank_path = Path(bank_path)
        self.recorder = NormalSampleRecorder(
            image_dir=Path(data_dir) / "normal",
            learning_trips=learning_trips,
        )

    def build(self):
        archive_current_bank(self.bank_path)
        self.recorder.prepare_learning()
        logger.info("学习插槽已就绪，等待车离开出发位: %s", self.recorder.image_dir)
        return True

    def on_event(self, event):
        """处理位置事件；两趟全部采集完成时返回 True。"""
        if event == "出发":
            if not self.recorder.is_recording:
                self.recorder.start_recording()
                logger.info("车已出发，开始本趟固定周期学习")
            return False

        if event == "到达":
            if not self.recorder.is_recording:
                return False
            if not self.recorder.finish_trip():
                return False
            if self.recorder.is_complete():
                return True
            logger.info(
                "第 %d/%d 趟学习完成，等待下一趟出发",
                self.recorder.completed_trips,
                self.recorder.learning_trips,
            )
        return False

    def active(self):
        return self.recorder.is_recording

    def decide(self):
        self.recorder.capture_once()
        return None

    def finish(self):
        logger.info("两趟学习完成，开始建立 normal bank")
        build_normal_bank(
            self.recorder.image_dir,
            self.bank_path,
            mask_dir=self.recorder.mask_dir,
            color_threshold=self.recorder.color_threshold,
            fabric_colors=self.recorder.fabric_colors,
        )

    def close(self):
        self.recorder.close()
