"""非停机测试：按检测结果顺序保存不重叠的异常窗口。"""

import json
import logging
import uuid
from collections import deque
from itertools import islice

from task_detection.postprocess import HEIGHT, WIDTH

logger = logging.getLogger(__name__)
MAX_EVENTS = 100


class VoteWindow:
    def __init__(self, root, interval):
        self.root = root
        self.interval = interval
        self.before = deque(maxlen=2)
        self.frames = []
        self.disabled = False

    def start_trip(self):
        self.finish_trip()
        self.trip_id = uuid.uuid4().hex
        self.armed = True
        self.next_trigger = 0.0

    def observe(self, result, hit, now):
        if self.disabled:
            return 0
        frame = {key: result[key] for key in (
            "sequence", "jpeg", "score", "threshold", "box", "peak", "bright_rejected",
            "detected_at_ns",
        )}
        frame["hit"] = hit
        if self.frames:
            frame["offset"] = self.frames[-1]["offset"] + 1
            self.frames.append(frame)
            if frame["offset"] == 2:
                self.armed = not hit
                return self._save("post_limit")
        elif hit and self.armed and now >= self.next_trigger:
            self.armed = False
            self.next_trigger = now + self.interval
            self.frames = list(self.before) + [frame]
            self.before.clear()
            for offset, item in enumerate(self.frames, 1 - len(self.frames)):
                item["offset"] = offset
        else:
            self.before.append(frame)
            if not hit:
                self.armed = True
        return 0

    def finish_trip(self):
        self.before.clear()
        return self._save("trip_end") if self.frames else 0

    def _save(self, reason):
        frames, self.frames = self.frames, []
        event_id = uuid.uuid4().hex
        directory = self.root / event_id
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            events = (p for p in self.root.iterdir() if p.is_dir())
            if sum(1 for _ in islice(events, MAX_EVENTS)) >= MAX_EVENTS:
                logger.warning("[测试] 窗口目录已达 %d 组，停止采样：%s", MAX_EVENTS, self.root)
                self.disabled = True
                return 0
            directory.mkdir()
            for frame in frames:
                frame["file"] = f"{frame['offset']:+d}.jpg"
                (directory / frame["file"]).write_bytes(frame.pop("jpeg"))
            record = {
                "event_id": event_id, "trip_id": self.trip_id,
                "box_coordinate_size_wh": [WIDTH, HEIGHT], "box_format": "xyxy",
                "before": -frames[0]["offset"], "after": frames[-1]["offset"],
                "complete": len(frames) == 5, "end_reason": reason,
                "frames": frames,
            }
            manifest = directory / "event.json"
            temp = directory / "event.json.tmp"
            temp.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
            temp.rename(manifest)
            return len(frames)
        except (OSError, ValueError, TypeError):
            self.disabled = True
            logger.exception("[测试] 窗口写入失败，停止采样：%s", directory)
            return 0
