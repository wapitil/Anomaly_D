"""采集任务：按趟采集正常布面图片，供 GPU 侧重新训练 EfficientAD。

板端不再建立 normal bank。采集结果落到 data/normal/<时间戳>/，
并写 manifest.json 记录相机预设、帧数和配置快照，方便回到开发机训练。
"""

import json
import logging
from datetime import datetime
from pathlib import Path

from device.device_camera import open_camera
from task_detection.base import Task

logger = logging.getLogger(__name__)


class CollectTask(Task):
    name = "采集"

    def __init__(self, config, root):
        self.config = config
        self.root = root
        self.total_trips = int(config["collect"].get("trips", 2))
        self.data_dir = config.resolve(config["paths"]["data_dir"])
        self.batch_dir = None
        self.stream = None
        self.preset = None
        self.last_sequence = 0
        self.trip = 0
        self.trip_active = False
        self.trip_dir = None
        self.count = 0

    def build(self):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.batch_dir = self.data_dir / "normal" / stamp
        self.batch_dir.mkdir(parents=True, exist_ok=False)
        self.stream, self.preset = open_camera(self.config)
        logger.info("采集任务已就绪: %s，等待车离开出发位", self.batch_dir)
        return True

    def on_event(self, event):
        if event == "出发":
            if self.trip_active or self.trip >= self.total_trips:
                return False
            self.trip += 1
            self.trip_dir = self.batch_dir / f"trip{self.trip}"
            self.trip_dir.mkdir(parents=True, exist_ok=True)
            self.trip_active = True
            logger.info("[采集] 开始第 %d/%d 趟", self.trip, self.total_trips)
            return False

        if event == "到达" and self.trip_active:
            self.trip_active = False
            logger.info(
                "[采集] 第 %d/%d 趟结束，本趟 %d 帧",
                self.trip,
                self.total_trips,
                len(list(self.trip_dir.glob("*.jpg"))),
            )
            if self.trip >= self.total_trips:
                return True
        return False

    def active(self):
        return self.trip_active

    def decide(self):
        sequence, jpeg = self.stream.next_frame(self.last_sequence, timeout=2)
        if jpeg is None or sequence == self.last_sequence:
            return None
        self.last_sequence = sequence
        name = f"{sequence:06d}.jpg"
        (self.trip_dir / name).write_bytes(jpeg)
        self.count += 1
        return None

    def finish(self):
        manifest = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "camera_preset": self.preset,
            "trips": self.total_trips,
            "frames": self.count,
            "config": self.config.data,
        }
        (self.batch_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("[采集] 完成，共 %d 帧，清单: %s", self.count, self.batch_dir / "manifest.json")

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream = None
            logger.info("采集相机已释放")
