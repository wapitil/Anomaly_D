"""板端生产入口。

main 线程只做两件事，检测/学习的具体执行都在 pipeline/ 的工作线程里：
1. 装配：启动流水线工作线程，再挂 GPIO 监听（设备自检跑通过才上生产，这里不做检查）；
2. 状态机：消费事件队列（GPIO 位置事件/学习请求）和工作线程通知，
   决定报警灯和异常归档。

线程全景：main + pipeline-worker（唯一持相机）+ 学习按钮线程 + 两个 GPIO 边沿回调。

数据目录统一在仓库根 data/，模型在 models/：
    data/normal/     学习采到的正常样本（建库输入，每次学习前清空）
    data/anomaly/    异常归档（待确认 / 停机 / 误报）
    models/current_memory_bank.npz   当前生效的 normal bank
"""

import logging
import sys
import threading
import time
from pathlib import Path
from queue import Empty, Queue

# main.py 在仓库根：仓库根给 core.vision / pipeline
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.vision.image_archive import save_anomaly_images
from pipeline import device
from pipeline.worker import PipelineWorker

logger = logging.getLogger(__name__)

DATA_DIR = REPO_ROOT / "data"
BANK_PATH = REPO_ROOT / "models" / "cur_feat.npz"  # 当前学习特征库


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def handle_notices(notices, state):
    """消费工作线程通知：异常、学习结束、模式失败。"""
    while True:
        try:
            kind, payload = notices.get_nowait()
        except Empty:
            return

        if kind == "anomaly":
            # 异常后本趟已由工作线程暂停；图片在 data/anomaly/待确认/，
            # 等停机/复机命令决定归档为"停机"还是"误报"。
            state.anomaly = payload
            state.phase = "alert"
            logger.warning(
                "检测到异常: score=%.6f threshold=%.6f，本趟已暂停，等待人工裁决",
                payload["score"],
                payload["threshold"],
            )

        elif kind == "learning_done":
            state.phase = "running"
            logger.info("学习完成，normal bank 已重建，检测已恢复")

        elif kind == "learning_failed":
            state.phase = "running"
            logger.error("学习流程失败: %s", payload)

        elif kind == "detection_unavailable":
            logger.warning("检测器未能启动: %s", payload)

        elif kind == "mode_error":
            logger.error("工作线程异常，当前模式已停止: %s", payload)


def handle_event(event, worker, state):
    """主线程状态机：停机/复机在本地处置，位置事件转给工作线程。

    停机/复机事件目前没有来源（server 已移入 rdk/backup/），保留分支以便
    后续重新接入命令通道时无需改动。
    """
    if event == "停机":
        if state.phase == "halted":  # 重复的停机命令，静默吞掉
            return
        if state.anomaly is not None:
            save_anomaly_images(state.anomaly, DATA_DIR / "anomaly", "停机")
            state.anomaly = None
        worker.stop_all()
        if state.phase == "learning":
            logger.warning("学习已被停机命令中止，需要重新发起学习")
        device.alarm_on()
        state.phase = "halted"
        return

    if event == "复机":
        if state.phase == "learning":
            logger.warning("学习中收到复机命令，忽略")
            return
        if state.anomaly is not None:
            save_anomaly_images(state.anomaly, DATA_DIR / "anomaly", "误报")
            state.anomaly = None
        device.alarm_off()
        if state.phase == "halted":
            logger.info("收到复机命令，关闭报警并恢复检测")
            worker.start_detection()
            state.phase = "running"
        worker.resume_trip()
        return

    # 停机/复机已在上面处理；剩下的事件（学习请求、出发、到达）在停机阶段一律不理。
    # 复机不能进这个拦截，否则 halted 就没有出口了。
    if state.phase == "halted":
        logger.info("设备停机中，忽略事件: %s", event)
        return

    if event == "学习请求":
        if state.phase != "running":
            logger.warning(
                "当前阶段 %s（%s），不适合发起新学习，忽略",
                state.phase,
                _PHASE_CN[state.phase],
            )
            return
        # 学习要占用相机：工作线程会先释放检测相机再准备学习。
        worker.start_learning()
        state.phase = "learning"
        logger.info("收到学习请求，等待车离开出发位")
        return

    # 出发 / 到达：按当前模式（检测或学习）在工作线程内处理
    worker.forward_event(event)


def setup_monitors(event_queue):
    """显式组装 GPIO 监听：需要哪个起哪个，职责一目了然。

    device.py 只提供监听原语；设备自检跑通过才上生产，这里不做检查。
    """
    device.setup_gpio()
    device.start_position_monitor(event_queue)
    threading.Thread(
        target=device.monitor_learn_button, args=(event_queue,), daemon=True
    ).start()
    logger.info("GPIO 监听已启动（出发位 / 停车位 / 学习按钮）")


class MainState:
    """主线程视角的整机阶段。同一时刻只处在一个阶段里。

    running(检测中) → alert(异常) → halted(停机) 是异常的处理链：
    alert 是人在看图，halted 是人已确认真异常；learning(学习中) 是从
    running 插进来的独立任务，结束自动回 running，不和 alert/halted 并存。
    """

    def __init__(self):
        self.phase = (
            "running"  # running 检测中 / alert 异常 / halted 停机 / learning 学习中
        )
        self.anomaly = None  # alert、halted 阶段随身带的待裁决结果（图片+分数）


# 阶段值只进代码不进日志：日志里永远显示中文
_PHASE_CN = {
    "running": "检测中",
    "alert": "异常",
    "halted": "停机",
    "learning": "学习中",
}


def main():
    setup_logging()

    event_queue = Queue()  # GPIO 监听的事件都进这里
    notices = Queue()  # 工作线程 → 主线程：异常结果、学习完成、失败通知

    worker = PipelineWorker(bank_path=BANK_PATH, data_dir=DATA_DIR, notices=notices)
    worker.start()

    setup_monitors(event_queue)
    state = MainState()
    worker.start_detection()

    try:
        while True:
            try:
                event = event_queue.get(timeout=0.2)
            except Empty:
                event = None

            if event is not None:
                handle_event(event, worker, state)
            handle_notices(notices, state)
            time.sleep(0.005)
    finally:
        worker.shutdown()


if __name__ == "__main__":
    main()
