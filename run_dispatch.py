"""调度主循环：固定 tick，事件 -> 通知 -> 结论 -> 错误 -> 状态同步 -> 心跳。

内部 phase 四档：running(检测中) / alert(异常待裁决) / stop(停机) 为主线，
collecting(采集中) 是从 running 插入的独立任务，结束自动回 running。

对人和灯展示五个显示状态，由 phase + worker.task_name 推导：
检测中 / 发现异常 / 采集中 / 停机 / 未检测(任务没在跑，含启动失败与崩溃)。
显示状态变化时打 [状态] 日志并驱动三色灯；未检测不亮灯。
"""

import logging
import queue
import time

from device import device_gpio as gpio
from run_worker import InferWorker
from task_detection.archive import archive_result

logger = logging.getLogger(__name__)

# 显示状态 -> (灯颜色, 是否闪烁)。未检测不亮灯。
LIGHTS = {
    "检测中": ("green", False),
    "采集中": ("green", True),
    "发现异常": ("red", True),
    "停机": ("red", False),
    "未检测": (None, False),
}


class Dispatcher:
    def __init__(self, worker: InferWorker, events: queue.Queue[str], config, root):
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
        self.display_state = None
        self.anomaly = None
        self.seen_result_at = 0.0
        self.seen_note_at = 0.0
        self.last_beat = 0.0

    def _display_state(self):
        """由 phase + worker.task_name 推导显示状态，纯读不改任何逻辑。"""
        if self.phase == "stop":
            return "停机"
        if self.phase == "collecting":
            return "采集中"
        if self.phase == "alert":
            return "发现异常"
        if self.worker.task_name is None:
            return "未检测"
        return "检测中"

    def _sync_display_state(self):
        """显示状态变化时打 [状态] 日志并驱动灯光。"""
        state = self._display_state()
        if state == self.display_state:
            return
        if self.display_state is None:
            logger.info("[状态] %s", state)
        else:
            logger.info("[状态] %s → %s", self.display_state, state)
        self.display_state = state
        color, blink = LIGHTS[state]
        gpio.set_color(color)
        gpio.set_blink(blink)

    def step(self):
        now = time.monotonic()
        self._drain_events()
        self._read_notes()
        self._read_result()
        self._read_error()
        self._sync_display_state()
        gpio.tick_lights()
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
            if self.phase == "stop":
                return
            if self.anomaly is not None:
                archive_result(self.anomaly, self.halt_dir)
                self.anomaly = None
            self.worker.switch(None)
            if self.phase == "collecting":
                logger.warning("采集已被停机命令中止，需要重新发起")
            gpio.alarm_on(self.alarm_pin)
            self.phase = "stop"
            return

        if event == "复机":
            if self.phase == "collecting":
                logger.warning("采集中收到复机命令，忽略")
                return
            if self.anomaly is not None:
                archive_result(self.anomaly, self.false_dir)
                self.anomaly = None
            gpio.alarm_off(self.alarm_pin)
            if self.phase == "stop" or self.worker.task_name is None:
                logger.debug("收到复机命令，重建检测任务")
                self.worker.switch("inspect")
            else:
                logger.debug("收到复机命令，恢复被暂停的本趟")
                self.worker.resume_trip()
            self.phase = "running"
            return

        if self.phase == "stop":
            logger.debug("设备停机中，忽略事件: %s", event)
            return

        if event == "学习请求":
            if self.phase != "running":
                logger.warning(
                    "当前状态 %s，忽略采集请求", self._display_state()
                )
                return
            self.worker.switch("collect")
            self.phase = "collecting"
            logger.info("[采集] 收到学习请求，等待车离开出发位开始采集")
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
            logger.debug("正常图采集完成，恢复检测")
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
        if self.phase in ("stop", "collecting"):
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
        logger.info("[心跳] %s", self._display_state())
