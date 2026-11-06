"""学习任务：出发/到达夹住的整趟行程采正常样本，采完自动建库。

只描述"学习这一趟怎么跑"，节奏和阶段由 dispatch.py 负责：
- build()    归档旧 bank、清空样本目录、提前打开并预热相机；
- on_event() 处理出发/到达事件，两趟全部采完时返回 True；
- decide()   每 0.5s 采一帧；
- finish()   用采到的样本重建 normal bank（耗时操作，相机已先释放）；
- close()    释放相机。
"""

import logging
from pathlib import Path

from vision.learn import Recorder, build_bank

logger = logging.getLogger(__name__)


from datetime import datetime


def archive_bank(bank, max_keep=5):
    """把旧 bank 按时间戳归档到同级 archive 目录，为重建腾出位置。"""
    path = Path(bank)
    if not path.exists():
        return

    target_dir = path.parent / "archive"
    target_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    previous = target_dir / f"{path.stem}.{stamp}{path.suffix}"
    path.replace(previous)
    logger.warning("旧 bank 已归档: %s", previous)

    archives = sorted(target_dir.glob(f"{path.stem}.*{path.suffix}"))
    for old in archives[:-max_keep]:
        old.unlink()
        logger.warning("清理旧归档: %s", old)


class LearnTask:
    name = "学习"

    def __init__(self, bank_path, data_dir, learning_trips=2):
        self.bank_path = Path(bank_path)
        self.recorder = Recorder(
            image_dir=Path(data_dir) / "normal",
            learning_trips=learning_trips,
        )

    def build(self):
        archive_bank(self.bank_path)
        self.recorder.prepare()
        logger.info("学习任务已就绪，等待车离开出发位: %s", self.recorder.image_dir)
        return True

    def on_event(self, event):
        """处理位置事件；两趟全部采集完成时返回 True。"""
        if event == "出发":
            if self.recorder.trip.start():
                logger.info(
                    "车已出发，开始第 %d/%d 趟学习",
                    self.recorder.trip.done + 1,
                    self.recorder.trip.total,
                )
            return False

        if event == "到达":
            if not self.recorder.trip.active:
                return False
            if not self.recorder.finish_trip():
                return False
            if self.recorder.trip.complete():
                return True
            logger.info(
                "第 %d/%d 趟学习完成（frames=%d），等待下一趟出发",
                self.recorder.trip.done,
                self.recorder.trip.total,
                self.recorder.trip.frames,
            )
        return False

    def active(self):
        return self.recorder.trip.active

    def decide(self):
        self.recorder.capture_once()
        return None

    def finish(self):
        logger.info("两趟学习完成，开始建立 normal bank")
        build_bank(self.recorder.image_dir, self.bank_path)

    def close(self):
        self.recorder.close()
