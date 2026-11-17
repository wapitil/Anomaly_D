"""推理线程：唯一持有相机和 BPU 的线程。

主循环（dispatch）每 0.1s 一拍做决策；本线程只做一帧一结论的体力活：
按 0.5s 周期调用当前任务的 decide()，结论写进共享字段（result / result_at），
不往任何队列里放——主循环每拍读最新值，用时间戳变化判断"有没有新结论"。

主循环发来的指令（切任务、出发/到达、复机）进 commands 队列，本线程 FIFO
执行；任务的建立和关闭都在本线程内完成，相机永远只被本线程触碰。
线程里抛的异常不外传：写进 self.error，由主循环下一拍读取并记日志，
当前任务已就地关闭，设备回到空闲等待新事件。
"""

import logging
import threading
import time
from pathlib import Path
from queue import Empty, Queue

from pipeline.tasks.inspect import InspectTask
from pipeline.tasks.learn import LearnTask
from pipeline.vision.learn import CAPTURE_INTERVAL

logger = logging.getLogger(__name__)

TASKS = {
    "inspect": InspectTask,
    "learn": LearnTask,
}


class InferWorker(threading.Thread):
    def __init__(self, bank_path, data_dir):
        super().__init__(daemon=True, name="infer-worker")
        self.bank_path = Path(bank_path)
        self.data_dir = Path(data_dir)

        self.commands = Queue()

        # ---- 共享字段：本线程写、主循环读，单次赋值 GIL 下不会撕开 ----
        self.task_name = None  # 当前任务名；None = 空闲
        self.result = None  # 最近一次异常结论（检测任务产生）
        self.result_at = 0.0  # 结论时刻；主循环靠它的变化识别新结论
        self.note = None  # 最近一条通知 (kind, payload)：学习完成/失败等
        self.note_at = 0.0  # 通知时刻；主循环同样靠变化识别
        self.error = None  # 线程内异常，主循环读后自行清空

        self.task = None
        self.next_tick = 0.0

    # ---- 主循环调用的指令接口（全部异步，进队即返回）----

    def switch(self, name):
        """切换任务：None 关掉当前任务回空闲；否则建新任务（旧的先释放）。"""
        self.commands.put(("switch", name))

    def send_event(self, event):
        """把出发/到达事件转给当前任务。"""
        self.commands.put(("event", event))

    def resume_trip(self):
        """复机后恢复被异常暂停的本趟检测。"""
        self.commands.put(("resume", None))

    def shutdown(self, timeout=5.0):
        self.commands.put(("shutdown", None))
        self.join(timeout=timeout)

    # ---- 线程主体 ----

    def run(self):
        logger.info("推理线程已启动")
        while True:
            command, payload = self._next_command()
            if command == "shutdown":
                self._close_task()
                break
            if command == "switch":
                self._switch(payload)
            elif command == "event":
                self._forward_event(payload)
            elif command == "resume":
                if self.task is not None:
                    self.task.resume()
            self._tick_if_due()
        logger.info("推理线程已退出")

    def _next_command(self):
        "worker线程 在主线程发出指令后立马去执行（同步）"
        try:
            return self.commands.get(timeout=0.05)
        except Empty:
            return (None, None)

    # ---- 指令处理（都在worker线程内执行）----

    def _switch(self, name):
        self._close_task()
        if name is None:
            self.task_name = None
            logger.info("非列表任务，返回")
            return

        task = TASKS[name](bank_path=self.bank_path, data_dir=self.data_dir)
        try:
            opened = task.build()
        except Exception as exc:
            logger.exception("%s 任务启动失败", task.name)
            self._set_note("start_failed", str(exc))
            return
        if not opened:
            self._set_note("not_ready", None)
            return

        self.task = task
        self.task_name = name
        self.next_tick = time.monotonic()
        logger.info("已切换到 %s 任务", task.name)

    def _forward_event(self, event):
        if self.task is None:
            logger.info("收到位置事件但没有活动任务，忽略: %s", event)
            return

        done = self.task.on_event(event)
        if done:
            self._finish_learning()
        elif isinstance(self.task, InspectTask) and event == "出发":
            # 出发后立即取第一帧，不等下一个周期。
            self.next_tick = time.monotonic()

    def _finish_learning(self):
        """学习采帧完成：先释放相机，再跑耗时的建库，最后直接恢复检测。"""
        task = self.task
        self._close_task()
        try:
            task.finish()
        except Exception as exc:
            logger.exception("建立 normal bank 失败")
            self._set_note("learn_failed", str(exc))
            self._switch("inspect")
            return
        self._set_note("learn_done", None)
        self._switch("inspect")

    def _close_task(self):
        "关闭旧任务"
        if self.task is not None:
            self.task.close()
            self.task = None
            logger.info("当前任务已关闭，相机已释放")

    # ---- 周期执行 ----

    def _tick_if_due(self):
        task = self.task
        if task is None or not task.active():
            return

        now = time.monotonic()
        if now < self.next_tick:
            return

        try:
            result = task.decide()
        except Exception as exc:
            logger.exception("任务执行异常，当前流程已停止")
            self._close_task()
            self.error = exc
            return

        # 保持每张画面的总周期为 0.5s；偶尔超时就重新对齐，避免连拍追赶。
        self.next_tick += CAPTURE_INTERVAL
        if self.next_tick < time.monotonic():
            self.next_tick = time.monotonic() + CAPTURE_INTERVAL

        if result is not None:
            self.result = result
            self.result_at = time.monotonic()

    def _set_note(self, kind, payload):
        self.note = (kind, payload)
        self.note_at = time.monotonic()
