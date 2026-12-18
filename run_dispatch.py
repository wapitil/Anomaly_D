"""调度主循环：固定 tick，事件 -> 通知 -> 结论 -> 状态同步。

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

logger = logging.getLogger(__name__)

# phase -> (灯颜色, 是否闪烁)。idle 不亮灯。
LIGHTS = {
    "running": ("green", False),  # 检测中：绿常亮
    "collecting": ("green", True),  # 采集中：绿闪
    "alert": ("red", True),  # 发现异常：红闪
    "stop": ("red", False),  # 停机：红常亮
    "idle": (None, False),  # 未检测：不亮灯
}

# phase → 控制台中文名称
PHASE_LABELS = {
    "running": "检测中",
    "alert": "发现异常",
    "collecting": "采集中",
    "stop": "已停机",
    "idle": "未检测",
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

        pins = config["gpio"]
        self.alarm_pin = pins["alarm_pin"]
        data_dir = config.resolve(config["paths"]["data_dir"])
        self.stop_dir = data_dir / "anomaly" / "停机"
        self.timeout_dir = data_dir / "anomaly" / "人工未操作"
        self.false_dir = data_dir / "anomaly" / "误报"

        self.phase = "idle"
        self.last_phase = None
        self.anomaly = None

        self.journal = config.journal
        state = self.journal.data
        self.executed = tuple(state['executed']) if state['executed'] else None
        self.latest = self.executed
        self.stopped_at = 0.0
        if state['stop']:
            self.phase = 'stop'
            self.stop_ids = tuple(state['stop'][3:])
            self.stopped_at = time.monotonic()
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
            detail = " (score=%.6f threshold=%.2f)" % self.anomaly
        if self.last_phase is None:
            logger.info("[状态] %s%s", PHASE_LABELS[self.phase], detail)
        else:
            logger.info("[状态] %s → %s%s", PHASE_LABELS[self.last_phase], PHASE_LABELS[self.phase], detail)
        self.last_phase = self.phase
        color, blink = LIGHTS[self.phase]
        gpio.set_color(color)
        gpio.set_blink(blink)
        if self.phase != "alert":
            self.status_queue.put(self.phase)

    def step(self):
        if self.journal.failed or not self.journal.data['valid'] or not self.poller.is_alive():
            self.phase = 'stop'
            gpio.alarm_on(self.alarm_pin)
            raise RuntimeError('设备身份、持久状态或轮询异常，保持保护输出')
        self._read_notes()
        self._drain_events()
        self._communication_deadline()
        self._sync_phase()
        self._sync_state()
        gpio.tick_lights()

    def _communication_deadline(self):
        with self.worker.control:
            pending = self.worker.pending
            if (self.phase != 'alert' or not pending or pending.get('closed')
                    or time.monotonic() - pending['opened'] < 180):
                return
            pending['closed'] = True
            self.worker.end_trip(None, time.monotonic())
            self.phase = 'running'
            self.anomaly = None
            logger.warning('等待裁决达到180秒，仅结束本趟，保留待对账事件 %s', pending['event_id'])

    def run(self):
        logger.info("[系统] 系统运行中")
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
        batch = []
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            if event == "停机" or (isinstance(event, tuple) and event and event[0] == "停机"):
                self._handle_event(event)
            else:
                batch.append(event)
        with self.worker.control:
            pending = self.worker.pending
            if pending and pending.get("alarm_id") and not pending.get("closed"):
                early = pending.pop("early_decision", None)
                if early is not None:
                    batch.insert(0, early)
        for event in batch:
            self._handle_event(event)

    def _handle_event(self, event):
        if isinstance(event, tuple) and event and event[0] in ("停机", "复机", "误报", "超时"):
            if len(event) != 3:
                return
            action, requested, key = event
            device, mid, seq, alarm, eid = key
            if (device != uplink._device_id() or mid != int(self.config["server"]["machine_id"])
                    or not 0 < requested <= time.monotonic() or seq <= 0):
                return
            if self.latest and (seq < self.latest[2] or (seq == self.latest[2] and key != self.latest)):
                return
            if not self.journal.data['valid'] or self.journal.failed:
                return
            if key == self.executed and action != self.journal.data['action']:
                return
            if key != self.executed:
                record = self.journal.data['alarms'].get(eid)
                historical = False
                with self.worker.control:
                    pending = self.worker.pending
                    if pending and not pending.get('closed') and eid == pending['event_id']:
                        if record and record['alarm_id']:
                            pending.update(uploaded=True, alarm_id=record['alarm_id'])
                        if pending.get("alarm_id") is None:
                            pending["early_decision"] = event
                            return
                        if alarm != pending["alarm_id"]:
                            return
                    elif record and record['alarm_id'] == alarm and self.phase != 'stop':
                        historical = True
                    elif action == '停机' and eid.startswith('manual-stop-') and self.phase != 'stop':
                        historical = True
                    elif self.phase != 'stop' or action != '复机' or (alarm, eid) != self.stop_ids:
                        return
                if historical:
                    self.journal.finish(key, action)
                    if action == '停机':
                        with self.worker.control:
                            if self.worker.pending:
                                self.worker.pending['closed'] = True
                                self.worker.pending = None
                        gpio.alarm_on(self.alarm_pin)
                        self.stopped_at = time.monotonic()
                        self.stop_ids = (alarm, eid)
                        self.phase = 'stop'
                        self.worker.switch(None)
                    self.executed = self.latest = key
                    self.status_queue.put(key)
                    return
                with self.journal.lock:
                    if not self.journal.data['valid']:
                        return
                    if action == '停机':
                        if self.phase == 'stop':
                            return
                        self.journal.finish(key, action)
                    if not self._apply(action, requested, (alarm, eid)):
                        return
                    if action != '停机':
                        self.journal.finish(key, action)
                self.executed = self.latest = key
            self.status_queue.put(key)
            return
        self._apply(event, None, None)

    def _apply(self, event, requested, ids):
        if event == "超时":
            if self.phase != "alert" or not ids:
                return
            with self.worker.control:
                pending = self.worker.pending
                if (not pending or pending.get("closed") or not pending.get("uploaded")
                        or ids != (pending.get("alarm_id"), pending.get("event_id"))):
                    return
                pending["closed"] = True
                self.worker.end_trip(self.timeout_dir, time.monotonic())
            self.anomaly = None
            self.phase = "running"
            return True
        if event == "停机":
            self.stopped_at = time.monotonic()
            if self.phase == "stop":
                if ids is not None:
                    return
                if ids != self.stop_ids:
                    self.stop_ids = None
                return
            with self.worker.control:
                pending = self.worker.pending
                gpio.alarm_on(self.alarm_pin)
                self.stop_ids = ids
                if pending is not None:
                    if ids and (ids[1] != pending.get("event_id") or
                                pending.get("alarm_id") not in (None, ids[0])):
                        self.stop_ids = None
                    pending["closed"] = True
            collecting = self.phase == "collecting"
            self.phase = "stop"
            self.worker.switch(None, self.stop_dir)
            self.anomaly = None
            if collecting:
                logger.warning("[采集] 停机中止采集，需重新发起")
            return True

        if event in ("复机", "误报"):
            self._read_notes()
            if (ids is None or type(requested) not in (int, float)
                    or not 0 < requested <= time.monotonic()):
                return
            if self.phase == "alert":
                with self.worker.control:
                    pending = self.worker.pending
                    # 轮询可能在报警前发出，使用本单随机事件号和回执判定归属。
                    if (not pending or pending.get("closed")
                            or ids[1] != pending.get("event_id")):
                        return
                    if ids[0] != pending["alarm_id"]:
                        return
                    pending["closed"] = True
            elif self.phase == "stop":
                if (event != '复机' or ids != self.stop_ids or requested <= self.stopped_at
                        or not self.executed or not self.journal.online):
                    return
                gpio.alarm_off(self.alarm_pin)
            else:
                return
            self.anomaly = None
            if self.phase in ("stop", "idle") or not self.worker.task_name:
                logger.debug("收到复机命令，重建检测任务")
                self.worker.switch('inspect', None if self.phase == 'stop' else self.false_dir)
            elif self.phase == "alert":
                logger.debug("收到复机命令，恢复被暂停的本趟")
                self.worker.resume_trip(self.false_dir)
            self.phase = "running"
            return True

        if self.phase == "stop":
            logger.debug("设备停机中，忽略事件: %s", event)
            return

        if event == "学习请求":
            if self.phase != "running":
                logger.warning("[采集] 忽略采集请求（状态：%s）", self.phase)
                return
            if not self.worker.switch("collect"):
                return
            self.phase = "collecting"
            logger.info("[采集] 收到学习请求，等待车离开出发位开始采集")
            return

        self.worker.send_event(event)

    # ---- 2. 通知 ----
    def _read_notes(self):
        while True:
            try:
                generation, kind, payload = self.worker.notes.get_nowait()
            except queue.Empty:
                return
            if self.phase == "stop" or generation != self.worker.generation:
                continue
            if kind == "collect_done" and self.phase == "collecting":
                self.phase = "idle"
            elif kind == "task_error":
                logger.error("[任务] %s", payload)
                if self.phase != "alert":
                    self.phase = "idle"
            elif kind == "alert" and self.phase in ("idle", "running"):
                self.anomaly = payload
                self.phase = "alert"

    # ---- 4. 状态上报（后台线程） ----
    def _status_loop(self):
        """后台消费状态队列并上报；网络请求不阻塞主循环。"""
        while True:
            try:
                try:
                    phase = self.status_queue.get(timeout=0.5)
                except queue.Empty:
                    phase = None
                if isinstance(phase, tuple):
                    if phase == self.executed and self.journal.online and uplink.post_output(self.config, phase):
                        with self.journal.lock:
                            if self.journal.data['executed'] == list(phase):
                                self.journal.update(ack=False)
                    continue
                if not self.journal.online or not self.journal.data['valid']:
                    continue
                pending = self.worker.pending
                if phase is not None and phase == self.phase and (
                        phase == "stop" or pending is None):
                    uplink.post_status(self.config, PHASE_STATUS[phase])
                if not pending or not pending.get("ready") or pending.get("uploaded"):
                    continue

                def current():
                    return (self.worker.pending is pending and not pending.get("closed")
                            and self.phase == 'alert' and self.journal.online
                            and time.monotonic() - pending['opened'] < 180
                            and self.journal.data['valid'])

                if not current() or time.monotonic() < pending.get("retry_at", 0):
                    continue
                try:
                    receipt = {}
                    if uplink.post_alarm(
                        self.config, pending["files"][-1], pending["captured_at"],
                        event_id=pending['event_id'], current=current, pending=receipt, metadata=pending,
                    ):
                        self.journal.receipt(pending['event_id'], receipt['alarm_id'])
                        with self.worker.control:
                            if current():
                                pending.update(uploaded=True, alarm_id=receipt['alarm_id'])
                finally:
                    pending["retry_at"] = time.monotonic() + 60
            except Exception:
                logger.exception("[状态] 上报线程异常")
