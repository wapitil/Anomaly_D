"""流水线工作线程：唯一持有相机的线程。

检测和学习互斥、永不同时运行，所以只开一个线程、按命令切换模式：
- 切换命令在同一队列里按 FIFO 执行，旧模式先释放相机，新模式再打开，
  相机永远只被当前模式持有，不需要仲裁；
- 模式活跃时按 0.5s 周期驱动一次取帧，节拍不受主线程事件处理影响；
- 异常结果和完成/失败通知放进 notices 队列，交给主线程处理。

主线程调用的方法全部是异步命令（进队列就返回），相机相关的耗时操作
（建库、BPU 启动）都在本线程内完成，不会阻塞主线程的事件循环。
"""

import logging
import threading
import time
from pathlib import Path
from queue import Empty, Queue

from core.vision.train import CAPTURE_INTERVAL
from pipeline.detector import DetectionMode
from pipeline.learning import LearningMode

logger = logging.getLogger(__name__)


class PipelineWorker(threading.Thread):
    def __init__(self, bank_path, data_dir, notices, interval=CAPTURE_INTERVAL):
        super().__init__(daemon=True, name="pipeline-worker")
        self.bank_path = Path(bank_path)
        self.data_dir = Path(data_dir)
        self.notices = notices
        self.interval = interval  # 忘记这里的间隔是干什么的

        self.commands = Queue()
        self.mode = None
        self.next_tick = 0.0
        self._shutdown = False

    # ---- 主线程调用的命令接口（全部异步，按 FIFO 顺序在本线程执行）----

    def start_detection(self):
        """启动检测模式（normal bank 不存在时线程内会记录日志并保持空闲）。"""
        self.commands.put(("start_detection", None))

    def start_learning(self):
        """切到学习模式：先释放检测相机，再归档旧 bank、准备样本目录。"""
        self.commands.put(("start_learning", None))

    def resume_trip(self):
        """复机后恢复被异常暂停的本趟检测。"""
        self.commands.put(("resume_trip", None))

    def stop_all(self):
        """停机：停止当前模式并释放相机。"""
        self.commands.put(("stop_all", None))

    def forward_event(self, event):
        """把出发/到达事件转给当前模式。"""
        self.commands.put(("event", event))

    def shutdown(self, timeout=5.0):
        self.commands.put(("shutdown", None))
        self.join(timeout=timeout)

    # ---- 线程主体 ----

    def run(self):
        # Thread.start() 内部会调用该对象的 run()
        logger.info("流水线工作线程已启动")
        while not self._shutdown:
            try:
                command, payload = self.commands.get(timeout=0.05)
            except Empty:
                command, payload = None, None
            self._execute_command(command, payload)
            self._tick_if_due()
        logger.info("流水线工作线程已退出")

    def _execute_command(self, command, payload):
        if command == "start_detection":
            self._start_detection()
        elif command == "start_learning":
            self._start_learning()
        elif command == "resume_trip":
            if isinstance(self.mode, DetectionMode):
                self.mode.resume()
        elif command == "stop_all":
            self._close_mode()
        elif command == "event":
            self._forward_event(payload)
        elif command == "shutdown":
            self._close_mode()
            self._shutdown = True

    def _tick_if_due(self):
        mode = self.mode
        if mode is None or not mode.active():
            return

        now = time.monotonic()
        if now < self.next_tick:
            return

        try:
            result = mode.tick()
        except Exception as exc:
            logger.exception("模式执行异常，停止当前流程")
            self._close_mode()
            self.notices.put(("mode_error", str(exc)))
            return

        # 保持每张画面的总周期为 interval；偶尔超时就重新对齐，避免连拍追赶。
        self.next_tick += self.interval
        if self.next_tick < time.monotonic():
            self.next_tick = time.monotonic() + self.interval

        if result is not None:
            self.notices.put(("anomaly", result))

    def _start_detection(self):
        self._close_mode()
        mode = DetectionMode(bank_path=self.bank_path, data_dir=self.data_dir)
        try:
            opened = mode.open()
        except Exception as exc:
            logger.exception("检测器启动失败")
            self.notices.put(("detection_unavailable", str(exc)))
            return
        if not opened:
            logger.warning("未找到正常特征库，暂不启动检测: %s", self.bank_path)
            return
        self.mode = mode
        logger.info("检测模式已启动")

    def _start_learning(self):
        self._close_mode()
        mode = LearningMode(data_dir=self.data_dir, bank_path=self.bank_path)
        try:
            mode.prepare()
        except Exception as exc:
            logger.exception("学习模式准备失败")
            self.notices.put(("learning_failed", str(exc)))
            return
        self.mode = mode

    def _forward_event(self, event):
        mode = self.mode
        if isinstance(mode, LearningMode):
            if mode.handle(event):
                self._finish_learning(mode)
        elif isinstance(mode, DetectionMode):
            if event == "出发":
                mode.begin_trip()
                self.next_tick = time.monotonic()
            elif event == "到达":
                mode.end_trip()
        else:
            logger.info("收到位置事件但没有活动模式，忽略: %s", event)

    def _finish_learning(self, mode):
        # 学习结束先释放相机，再跑耗时的建库，最后直接恢复检测。
        mode.close()
        self.mode = None
        try:
            mode.build_bank()
        except Exception as exc:
            logger.exception("建立 normal bank 失败")
            self.notices.put(("learning_failed", str(exc)))
            return
        self.notices.put(("learning_done", None))
        self._start_detection()

    def _close_mode(self):
        if self.mode is not None:
            self.mode.close()
            self.mode = None
            logger.info("当前模式已停止，相机已释放")
