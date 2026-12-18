"""推理线程：唯一持有相机和 BPU 的线程。

主循环每 0.1s 做决策，本线程按配置周期完成一帧处理。
一切错误都写 task_error 通知（启动失败/运行崩溃/收尾失败共用），避免主循环停留在错误阶段。
"""

import logging
import threading
import time
from pathlib import Path
from queue import Empty, Queue

from config import Config
from task_detection.archive import archive_result
from task_detection.base import Task
from task_detection.collect import CollectTask
from task_detection.inspect import InspectTask

logger = logging.getLogger(__name__)

TASKS: dict[str, type[Task]] = {"inspect": InspectTask, "collect": CollectTask}


class InferWorker(threading.Thread):
    def __init__(self, config: Config, root: Path):
        super().__init__(daemon=True, name="infer-worker")
        self.config = config
        self.root = root
        self.commands = Queue()

        self.task: Task | None = None
        self.task_name: str | None = None
        self.task_kind: str | None = None
        self.notes = Queue()
        self.generation = 0
        self.active_generation = 0
        self.pending = None
        self.control = threading.Lock()
        self.next_tick = 0.0
        self.depart_after = 0.0
        self.duration = float(config["timing"]["detect_duration"])

    # ---- 主循环调用的接口 ----
    def switch(self, name, target=None):
        with self.control:
            if name == "collect" and self.pending is not None:
                return False
            self.generation += 1
            self.commands.put(("switch", (self.generation, name, target)))
            return True

    def send_event(self, event):
        self.commands.put(("event", event))

    def end_trip(self, target, cutoff):
        self.commands.put(("end_trip", (target, cutoff)))

    def _end_trip(self, target, cutoff):
        if target is None:
            self.pending = None  # 通信等待结束，原图仍归持久日志持有
        else:
            self._archive(target)
        self.depart_after = cutoff
        if self.task_kind == "inspect" and self.task is not None:
            self.task.trip_active = False
            self.task.paused = False

    def resume_trip(self, target):
        self.commands.put(("resume", target))

    def shutdown(self, timeout=5.0):
        self.commands.put(("shutdown", None))
        self.join(timeout=timeout)

    # ---- 线程主体 ----
    def run(self):
        logger.debug("推理线程已启动")
        while True:
            command, payload = self._next_command()
            if command == "shutdown":
                self._close_task()
                break
            try:
                if command == "switch":
                    generation, name, target = payload
                    if target is not None:
                        self._archive(target)
                    if name is not None and generation != self.generation:
                        continue
                    self.active_generation = generation
                    self._switch(name)
                elif command == "event":
                    self._forward_event(payload)
                elif command == "end_trip":
                    self._end_trip(*payload)
                elif command == "resume":
                    self._archive(payload)
                    if self.active_generation == self.generation:
                        self._resume()
                self._tick_if_due()
            except Exception as exc:
                # 最后防线：连命令处理都兜不住时报一次 task_error 再退出线程
                logger.exception("[任务] 推理线程异常，线程退出")
                self._fail(exc)
                break
        logger.debug("推理线程已退出")

    def _next_command(self):
        try:
            return self.commands.get(timeout=0.05)
        except Empty:
            return None, None

    # ---- 指令处理 ----
    def _switch(self, name):
        if name is not None and name == self.task_kind and self.task is not None:
            return
        old = self.task_name
        self._close_task()
        if name is None:
            logger.debug("[任务] %s → 未检测", old or "未检测")
            return

        try:
            task = TASKS[name](self.config, self.root)
            opened = task.build()
        except Exception as exc:
            logger.exception("[任务] %s 启动失败", name)
            self._set_note("task_error", f"启动失败（相机/BPU 加载不出来）: {exc}")
            return
        if not opened:
            self._set_note("task_error", f"{name} 启动条件不满足（相机/BPU 未就绪）")
            return

        self.task = task
        self.task_name = task.name
        self.task_kind = name
        self.next_tick = time.monotonic()
        logger.debug("[任务] %s → %s", old or "未检测", task.name)

    def _forward_event(self, event):
        if self.active_generation != self.generation:
            return
        if self.task is None:
            logger.debug("收到位置事件但没有活动任务，忽略: %s", event)
            return
        try:
            if isinstance(event, tuple) and event[0] == "出发":
                event, started = event
                if not self.depart_after < started <= time.monotonic():
                    return
                deadline = started + self.duration
                if time.monotonic() >= deadline or self.task.trip_active:
                    return
                self.task.deadline = deadline
                if self.task_kind == 'inspect':
                    self.task.departure = started
            elif event == "出发" and self.depart_after:
                return
            done = self.task.on_event(event)
        except Exception as exc:
            self._fail(exc)
            return
        if done:
            self._finish_task()
        elif self.task_kind == "inspect" and event == "出发":
            self.next_tick = time.monotonic()

    def _archive(self, target):
        result = self.pending
        if result is None:
            return
        try:
            archive_result(result, target)
        except Exception as exc:
            logger.error("[检测] 归档失败：%s", exc)
        finally:
            self.pending = None

    def _resume(self):
        if self.task is not None and hasattr(self.task, "resume"):
            self.task.resume()

    def _finish_task(self):
        task, kind = self.task, self.task_kind
        self._close_task()
        if kind == "collect" and task is not None:
            try:
                task.finish()
            except Exception as exc:
                logger.exception("[采集] 收尾失败")
                self._set_note("task_error", f"采集收尾失败: {exc}")
            else:
                self._set_note("collect_done", None)
        if self.active_generation == self.generation:
            self._switch("inspect")

    def _close_task(self):
        if self.task is not None:
            self.task.close()
            self.task = None
            self.task_name = None
            self.task_kind = None
            logger.debug("当前任务已关闭，相机/BPU 已释放")

    def _fail(self, exc):
        self._close_task()
        self._set_note("task_error", f"任务运行出错: {exc}")

    # ---- 周期执行 ----
    def _tick_if_due(self):
        task = self.task
        if task is None or self.active_generation != self.generation:
            return
        now = time.monotonic()
        if task.trip_active and now >= task.deadline:
            self._forward_event("到达")
            return
        if not task.active() or now < self.next_tick:
            return
        try:
            result = task.decide()
        except Exception as exc:
            logger.exception("[任务] 执行异常，当前流程已停止")
            self._fail(exc)
            return

        interval = float(self.config.get("timing", {}).get("frame_interval", 0.5))
        self.next_tick += interval
        if self.next_tick < time.monotonic():
            self.next_tick = time.monotonic() + interval

        if result is not None:
            task.report(result)
            if not result.get('ready'):
                self.config.journal.failed = True
                raise RuntimeError('异常留证失败，禁止继续检测')
            self.config.journal.remember(result)
            with self.control:
                if self.active_generation != self.generation:
                    return
                self.pending = result
                self._set_note("alert", (result["score"], result["threshold"]))

    def _set_note(self, kind, payload):
        self.notes.put((self.active_generation, kind, payload))
