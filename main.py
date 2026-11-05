"""板端生产入口。

main 线程只做两件事，检测/学习的具体执行都在 pipeline/ 的工作线程里：
1. 装配：显式组装 GPIO 监听线程、启动流水线线程。硬件自检在
   rdk/hardware/test_hardware.py，测试通过后才跑 main，这里不做设备检查；
2. 状态机：消费事件队列（GPIO 位置事件/学习请求）和工作线程通知，
   决定报警灯和异常归档。

线程全景：main + pipeline-worker（唯一持相机）+ GPIO 监听 x3。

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

# main.py 在仓库根：仓库根给 core.vision / pipeline，rdk/ 给 hardware
REPO_ROOT = Path(__file__).resolve().parent
RDK_DIR = REPO_ROOT / "rdk"
for path in (str(REPO_ROOT), str(RDK_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from core.vision.image_archive import save_anomaly_images
from pipeline import device
from pipeline.worker import PipelineWorker

logger = logging.getLogger(__name__)

DATA_DIR = REPO_ROOT / "data"
BANK_PATH = REPO_ROOT / "models" / "current_memory_bank.npz"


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
            state.pending_anomaly = payload
            logger.warning(
                "检测到异常: score=%.6f threshold=%.6f，本趟已暂停",
                payload["score"],
                payload["threshold"],
            )

        elif kind == "learning_done":
            state.learning_active = False
            logger.info("学习完成，normal bank 已重建，检测已恢复")

        elif kind == "learning_failed":
            state.learning_active = False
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
        if state.pending_anomaly is not None:
            save_anomaly_images(state.pending_anomaly, DATA_DIR / "anomaly", "停机")
            state.pending_anomaly = None
        if not state.machine_stopped:
            logger.warning("收到停机命令，停止检测并打开报警")
            worker.stop_all()
            if state.learning_active:
                state.learning_active = False
                logger.warning("当前学习已中止，需要重新发起学习")
            state.machine_stopped = True
            device.alarm_on()
        return

    if event == "复机":
        if state.pending_anomaly is not None:
            save_anomaly_images(state.pending_anomaly, DATA_DIR / "anomaly", "误报")
            state.pending_anomaly = None
        device.alarm_off()
        if state.machine_stopped:
            logger.info("收到复机命令，关闭报警并恢复检测")
            worker.start_detection()
            state.machine_stopped = False
        else:
            logger.info("收到复机命令，已关闭报警灯")
        worker.resume_trip()
        return

    if state.machine_stopped:
        logger.info("设备停机中，忽略事件: %s", event)
        return

    if event == "学习请求":
        if state.learning_active:
            logger.warning("学习任务正在进行，忽略重复请求")
            return
        # 学习要占用相机：工作线程会先释放检测相机再准备学习。
        worker.start_learning()
        state.learning_active = True
        logger.info("收到学习请求，等待车离开出发位")
        return

    # 出发 / 到达：按当前模式（检测或学习）在工作线程内处理
    worker.forward_event(event)


def setup_monitors(event_queue):
    """显式组装 GPIO 监听：需要哪个起哪个，职责一目了然。

    device.py 只提供监听原语；设备自检归 rdk/hardware/test_hardware.py。
    """
    device.setup_gpio()
    device.start_position_monitor(event_queue)
    threading.Thread(
        target=device.monitor_learn_button, args=(event_queue,), daemon=True
    ).start()
    logger.info("GPIO 监听已启动（出发位 / 停车位 / 学习按钮）")


class MainState:
    """主线程持有的生产状态。检测/学习的运行细节都在工作线程里。"""

    def __init__(self):
        self.machine_stopped = False
        self.learning_active = False
        self.pending_anomaly = None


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
