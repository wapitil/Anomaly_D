"""调度主循环：固定 tick，step() 五件事顺序固定。

把 GPIO 事件、推理线程结论、报警灯和异常归档串起来。
线程模型：推理线程只写共享字段，本循环每拍读最新值——没有通知队列。

step() 的顺序不能换：
1. 取事件      队列非阻塞逐条取，处理停机/复机/学习/出发/到达；
2. 读通知      学习完成/失败、任务起不来的边沿（靠 note_at 时间戳变化识别）；
3. 读结论      新异常 → 阶段切 alert、开报警灯，等人工裁决；
4. 查线程错误  推理线程抛了异常就地记日志；
5. 心跳        每 BEAT 秒一行，阶段/任务/待裁决状态一目了然。

四阶段状态机：running(检测中) → alert(异常) → halted(停机) 是异常的处理链，
alert 是人在看图，halted 是人已确认真异常；learning(学习中) 是从 running
插进来的独立任务，结束自动回 running，不和 alert/halted 并存。
"""

import logging
import time

from worker import InferWorker

from pipeline import device
from vision.detector import save_anomaly_images

logger = logging.getLogger(__name__)

TICK = 0.1  # 主循环节拍；GPIO 事件处理和结论读取都不需要更快
BEAT = 5.0  # 心跳日志周期

# 阶段值只进代码不进日志：日志里永远显示中文
PHASE_CN = {
    "running": "检测中",
    "alert": "异常",
    "halted": "停机",
    "learning": "学习中",
}


class Dispatcher:
    def __init__(self, worker: InferWorker, events, data_dir):
        self.worker = worker
        self.events = events
        self.data_dir = data_dir

        # ---- 跨拍记忆 ----
        self.phase = "running"
        self.anomaly = None  # alert、halted 阶段随身带的待裁决结果（图片+分数）
        self.seen_result_at = 0.0  # 上次处理过的结论时间戳
        self.seen_note_at = 0.0  # 上次处理过的通知时间戳
        self.last_beat = 0.0

    def step(self):
        now = time.monotonic()

        self._drain_events()
        self._read_notes()
        self._read_result()
        self._read_error()

        if now - self.last_beat >= BEAT:
            self._beat(now)

    def run(self):
        logger.info("主循环开始，Ctrl-C 退出")
        next_at = time.monotonic()
        while True:
            self.step()
            # 用累加对齐节拍而不是 sleep(TICK)：后者每拍多出几毫秒，越走越偏。
            # 落后太多时直接重置，不追债。
            next_at += TICK
            wait = next_at - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                next_at = time.monotonic()

    def close(self):
        self.worker.shutdown()

    # ---- 1. 事件 ----

    def _drain_events(self):
        """队列里可能积压多条，全部处理完为止。"""
        while True:
            try:
                event = self.events.get_nowait()
            except Exception:
                return
            self._handle_event(event)

    def _handle_event(self, event):
        """主循环状态机：停机/复机在本地处置，位置事件转给推理线程。

        停机/复机事件目前没有来源（server 已移入 backup/），保留分支以便
        后续重新接入命令通道时无需改动。
        """
        if event == "停机":
            if self.phase == "halted":  # 重复的停机命令，静默吞掉
                return
            if self.anomaly is not None:
                save_anomaly_images(self.anomaly, self.data_dir / "anomaly", "停机")
                self.anomaly = None
            self.worker.switch(None)
            if self.phase == "learning":
                logger.warning("学习已被停机命令中止，需要重新发起学习")
            device.alarm_on()
            self.phase = "halted"
            return

        if event == "复机":
            if self.phase == "learning":
                logger.warning("学习中收到复机命令，忽略")
                return
            if self.anomaly is not None:
                save_anomaly_images(self.anomaly, self.data_dir / "anomaly", "误报")
                self.anomaly = None
            device.alarm_off()
            if self.phase == "halted":
                logger.info("收到复机命令，关闭报警并恢复检测")
                self.worker.switch("inspect")
            else:  # alert：异常是误报，恢复被暂停的本趟
                self.worker.resume_trip()
            self.phase = "running"
            return

        # 停机/复机已在上面处理；剩下的学习请求、出发、到达在停机阶段一律不理。
        # 复机不能进这个拦截，否则 halted 就没有出口了。
        if self.phase == "halted":
            logger.info("设备停机中，忽略事件: %s", event)
            return

        if event == "学习请求":
            if self.phase != "running":
                logger.warning(
                    "当前阶段 %s，不适合发起新学习，忽略",
                    PHASE_CN[self.phase],
                )
                return
            # 学习要占用相机：推理线程会先释放检测任务再准备学习。
            self.worker.switch("learn")
            self.phase = "learning"
            logger.info("收到学习请求，等待车离开出发位")
            return

        # 出发 / 到达：转给推理线程的当前任务
        self.worker.send_event(event)

    # ---- 2. 通知 ----

    def _read_notes(self):
        if self.worker.note_at == self.seen_note_at:
            return
        self.seen_note_at = self.worker.note_at
        kind, payload = self.worker.note

        if kind == "learn_done":
            self.phase = "running"
            logger.info("学习完成，normal bank 已重建，检测已恢复")
        elif kind == "learn_failed":
            self.phase = "running"
            logger.error("学习流程失败: %s", payload)
        elif kind == "not_ready":
            logger.warning("任务未能启动，设备保持空闲")
        elif kind == "start_failed":
            logger.error("任务启动失败: %s", payload)
            if self.phase == "learning":
                # 学习任务没起来，阶段别卡在 learning 里出不来。
                self.phase = "running"

    # ---- 3. 结论 ----

    def _read_result(self):
        if self.worker.result_at == self.seen_result_at:
            return
        self.seen_result_at = self.worker.result_at

        # 异常后本趟已由推理线程暂停；图片在 data/anomaly/待确认/，
        # 等停机/复机命令决定归档为"停机"还是"误报"。
        self.anomaly = self.worker.result
        self.phase = "alert"
        logger.warning(
            "检测到异常: score=%.6f threshold=%.6f，本趟已暂停，等待人工裁决",
            self.anomaly["score"],
            self.anomaly["threshold"],
        )

    # ---- 4. 线程错误 ----

    def _read_error(self):
        if self.worker.error is None:
            return
        logger.error("推理线程异常，当前任务已停止: %s", self.worker.error)
        self.worker.error = None
        if self.phase == "learning":
            self.phase = "running"

    # ---- 5. 心跳 ----

    def _beat(self, now):
        self.last_beat = now
        task = self.worker.task_name or "空闲"
        pending = "有" if self.anomaly is not None else "无"
        logger.info(
            "[心跳] 阶段=%s 任务=%s 待裁决=%s",
            PHASE_CN[self.phase],
            task,
            pending,
        )
