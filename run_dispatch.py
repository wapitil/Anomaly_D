"""调度主循环：固定 tick，事件 -> 通知 -> 结论 -> 错误 -> 心跳。

四阶段：running(检测中) / alert(异常待裁决) / halted(停机) 为主线，
collecting(采集中) 是从 running 插入的独立任务，结束自动回 running。
"""

import logging
import queue
import time

from deploy import device_gpio as gpio
from task_detection.archive import archive_result

logger = logging.getLogger(__name__)

PHASE_CN = {
    "running": "检测中",
    "alert": "异常",
    "halted": "停机",
    "collecting": "采集中",
}


class Dispatcher:
    def __init__(self, worker, events, config, root):
        self.worker = worker
        self.events = events
        self.config = config
        self.root = root

        timing = config.get("timing", {})
        self.tick = float(timing.get("tick", 0.1))
        self.beat = float(timing.get("beat", 5.0))

        pins = config["gpio"]
        self.learn_pin = pins["learn_pin"]
        self.alarm_pin = pins["alarm_pin"]
        data_dir = config.resolve(config["paths"]["data_dir"])
        self.halt_dir = data_dir / "anomaly" / "停机"
        self.false_dir = data_dir / "anomaly" / "误报"

        self.phase = "running"
        self.anomaly = None
        self.seen_result_at = 0.0
        self.seen_note_at = 0.0
        self.last_beat = 0.0

    def step(self):
        now = time.monotonic()
        self._drain_events()
        self._read_notes()
        self._read_result()
        self._read_error()
        if now - self.last_beat >= self.beat:
            self._beat(now)

    def run(self):
        logger.info("主循环开始，Ctrl-C 退出")
        next_at = time.monotonic()
        while True:
            self.step()
            next_at += self.tick
            wait = next_at - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                next_at = time.monotonic()

    def close(self):
        self.worker.shutdown()

    # ---- 1. 事件 ----
    def _drain_events(self):
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                return
            self._handle_event(event)

    def _handle_event(self, event):
        if event == "停机":
            if self.phase == "halted":
                return
            if self.anomaly is not None:
                archive_result(self.anomaly, self.halt_dir)
                self.anomaly = None
            self.worker.switch(None)
            if self.phase == "collecting":
                logger.warning("采集已被停机命令中止，需要重新发起")
            gpio.alarm_on(self.alarm_pin)
            self.phase = "halted"
            return

        if event == "复机":
            if self.phase == "collecting":
                logger.warning("采集中收到复机命令，忽略")
                return
            if self.anomaly is not None:
                archive_result(self.anomaly, self.false_dir)
                self.anomaly = None
            gpio.alarm_off(self.alarm_pin)
            if self.phase == "halted" or self.worker.task_name is None:
                logger.info("收到复机命令，恢复检测")
                self.worker.switch("inspect")
            else:
                logger.info("收到复机命令，恢复被暂停的本趟")
                self.worker.resume_trip()
            self.phase = "running"
            return

        if self.phase == "halted":
            logger.info("设备停机中，忽略事件: %s", event)
            return

        if event == "学习请求":
            if self.phase != "running":
                logger.warning("当前阶段 %s，忽略采集请求", PHASE_CN.get(self.phase, self.phase))
                return
            self.worker.switch("collect")
            self.phase = "collecting"
            logger.info("收到学习请求，等待车离开出发位开始采集")
            return

        self.worker.send_event(event)

    # ---- 2. 通知 ----
    def _read_notes(self):
        if self.worker.note_at == self.seen_note_at:
            return
        self.seen_note_at = self.worker.note_at
        kind, payload = self.worker.note

        if kind == "collect_done":
            self.phase = "running"
            logger.info("正常图采集完成，已恢复到检测")
        elif kind == "collect_failed":
            self.phase = "running"
            logger.error("采集收尾失败: %s", payload)
        elif kind in ("not_ready", "start_failed", "task_failed"):
            if kind == "not_ready":
                logger.warning("任务未能启动，设备保持空闲: %s", payload)
            elif kind == "start_failed":
                logger.error("任务启动失败: %s", payload)
            else:
                logger.error("任务运行失败，已回到空闲: %s", payload)
            if self.phase == "collecting":
                self.phase = "running"

    # ---- 3. 结论 ----
    def _read_result(self):
        if self.worker.result_at == self.seen_result_at:
            return
        self.seen_result_at = self.worker.result_at
        if self.phase in ("halted", "collecting"):
            return
        self.anomaly = self.worker.result
        self.phase = "alert"
        logger.warning(
            "检测到异常: score=%.6f threshold=%.2f，本趟已暂停，等待人工裁决",
            self.anomaly["score"],
            self.anomaly["threshold"],
        )

    # ---- 4. 线程错误 ----
    def _read_error(self):
        if self.worker.error is None:
            return
        logger.error("推理线程异常: %s", self.worker.error)
        self.worker.error = None

    # ---- 5. 心跳 ----
    def _beat(self, now):
        self.last_beat = now
        logger.info(
            "[心跳] 阶段=%s 任务=%s 待裁决=%s",
            PHASE_CN.get(self.phase, self.phase),
            self.worker.task_name or "空闲",
            "有" if self.anomaly is not None else "无",
        )
