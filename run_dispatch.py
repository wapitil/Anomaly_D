"""调度主循环：固定 tick，事件 -> 通知 -> 结论 -> 状态同步 -> 心跳。

phase 是唯一状态源，五档（英文标识，注释为中文）：
- running    检测中：检测任务在跑，逐帧出结论
- alert      发现异常：本趟暂停，等人工裁决（复机=误报 / 停机=真问题）
- collecting 采集中：采正常图，结束自动回检测
- stop       停机：任务已关，报警灯亮，只认复机
- idle       未检测：任务没在跑（开机未启动 / 启动失败 / 崩溃），不亮灯

running 与 idle 由 worker.task_name 自动同步：任务在跑是 running，
没在跑是 idle；其余三档由本模块控制。状态变化时打 [状态] 日志并驱动三色灯。
"""

import logging
import queue
import threading
import time

import uplink
from device import device_gpio as gpio
from run_worker import InferWorker
from task_detection.archive import archive_result

logger = logging.getLogger(__name__)

# phase -> (灯颜色, 是否闪烁)。idle 不亮灯。
LIGHTS = {
    "running": ("green", False),  # 检测中：绿常亮
    "collecting": ("green", True),  # 采集中：绿闪
    "alert": ("red", True),  # 发现异常：红闪
    "stop": ("red", False),  # 停机：红常亮
    "idle": (None, False),  # 未检测：不亮灯
}

# phase → 协议三态（learning / detecting / idle）
PHASE_STATUS = {
    "running": "detecting",
    "alert": "detecting",
    "collecting": "learning",
    "stop": "idle",
    "idle": "idle",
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
        self.alarm_pin = pins["alarm_pin"]
        data_dir = config.resolve(config["paths"]["data_dir"])
        self.stop_dir = data_dir / "anomaly" / "停机"
        self.false_dir = data_dir / "anomaly" / "误报"

        self.phase = "idle"
        self.last_phase = None
        self.anomaly = None
        self.seen_result_at = 0.0
        self.seen_note_at = 0.0
        self.last_beat = 0.0

        self.status_queue = queue.Queue()
        threading.Thread(
            target=self._status_loop, daemon=True, name="status-upload"
        ).start()

    def _sync_phase(self):
        """running 与 idle 由任务状态同步：任务在跑是 running，没在跑是 idle。"""
        if self.phase in ("running", "idle"):
            self.phase = "running" if self.worker.task_name else "idle"

    def _sync_state(self):
        """phase 变化时打 [状态] 日志、驱动灯光并上报服务器。"""
        if self.phase == self.last_phase:
            return
        # 异常结论的分数并入状态行，避免同一次检出打两条日志
        detail = ""
        if self.phase == "alert" and self.anomaly is not None:
            detail = " (score=%.6f threshold=%.2f)" % (
                self.anomaly["score"],
                self.anomaly["threshold"],
            )
        if self.last_phase is None:
            logger.info("[状态] %s%s", self.phase, detail)
        else:
            logger.info("[状态] %s → %s%s", self.last_phase, self.phase, detail)
        self.last_phase = self.phase
        color, blink = LIGHTS[self.phase]
        gpio.set_color(color)
        gpio.set_blink(blink)
        self.status_queue.put(PHASE_STATUS[self.phase])

    def step(self):
        now = time.monotonic()
        self._drain_events()
        self._read_notes()
        self._read_result()
        self._sync_phase()
        self._sync_state()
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
                archive_result(self.anomaly, self.stop_dir)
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
            if self.phase in ("stop", "idle"):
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
                logger.warning("当前状态 %s，忽略采集请求", self.phase)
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
            self.phase = "idle"
            logger.debug("正常图采集完成，回到检测")
        elif kind == "task_error":
            logger.error("任务出错，设备回到未检测: %s", payload)
            if self.phase != "stop":
                self.phase = "idle"

    # ---- 3. 结论 ----
    def _read_result(self):
        if self.worker.result_at == self.seen_result_at:
            return
        self.seen_result_at = self.worker.result_at
        if self.phase in ("stop", "collecting"):
            return
        self.anomaly = self.worker.result
        self.phase = "alert"

    # ---- 4. 心跳 ----
    def _beat(self, now):
        self.last_beat = now
        logger.debug("[心跳] %s", self.phase)

    # ---- 5. 状态上报（后台线程） ----
    def _status_loop(self):
        """后台消费状态队列并上报；网络请求不阻塞主循环。"""
        while True:
            status = self.status_queue.get()
            try:
                uplink.post_status(self.config, status)
            except Exception:
                logger.exception("状态上报线程异常")
