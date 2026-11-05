"""学习模式：限位触发两趟正常样本采集，结束后重建 normal bank。

本模块只描述"学习这一趟怎么跑"，线程调度由 worker.py 负责：
- prepare()     归档旧 bank、清空样本目录、提前打开并预热相机；
- handle()      处理开始/停止限位事件，两趟全部完成时返回 True；
- tick()        每个 0.5s 周期采一帧（11s 延时和颜色标定由 recorder 内部处理）；
- build_bank()  用采到的样本重建 normal bank（耗时操作，跑在工作线程里）；
- close()       释放相机。
"""
import logging
from pathlib import Path

from core.vision.patchcore import build_normal_bank
from core.vision.train import NormalSampleRecorder

logger = logging.getLogger(__name__)


def archive_current_bank(memory_bank_path):
    """把当前 normal bank 改名归档，为重建腾出位置。"""
    path = Path(memory_bank_path)
    if not path.exists():
        return
    previous = path.with_name("previous_memory_bank.npz")
    path.replace(previous)
    logger.warning("旧 normal bank 已归档: %s", previous)


class LearningMode:
    def __init__(self, data_dir, bank_path, learning_trips=2, output_size=(320, 180)):
        self.bank_path = Path(bank_path)
        self.recorder = NormalSampleRecorder(
            image_dir=Path(data_dir) / "normal_training_images",
            inspection_dir=Path(data_dir) / "learning_inspection_images",
            learning_trips=learning_trips,
            output_size=output_size,
        )

    def prepare(self):
        archive_current_bank(self.bank_path)
        self.recorder.prepare_learning()
        logger.info("学习模式已就绪，等待开始限位触发: %s", self.recorder.image_dir)

    def handle(self, event):
        """处理限位事件；两趟全部采集完成时返回 True。"""
        if event == "开始限位":
            if not self.recorder.is_recording:
                self.recorder.start_recording()
                logger.info("开始限位触发，开始本趟固定周期学习")
            return False

        if event == "停止限位":
            if not self.recorder.is_recording:
                return False
            if not self.recorder.finish_trip():
                return False
            if self.recorder.is_complete():
                return True
            logger.info(
                "第 %d/%d 趟学习完成，等待开始限位触发下一趟",
                self.recorder.completed_trips,
                self.recorder.learning_trips,
            )
        return False

    def active(self):
        return self.recorder.is_recording

    def tick(self):
        self.recorder.capture_once()

    def build_bank(self):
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
