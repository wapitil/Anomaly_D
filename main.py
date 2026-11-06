"""板端生产入口。没有参数、没有模拟：事件从 GPIO 来，结论写归档目录。

整份文件只做"装配 + 收尾"：事件队列、推理线程和调度器在这里接起来。
循环在 pipeline/dispatch.py，帧处理在 pipeline/tasks/，算法在 vision/。

    python main.py

数据目录统一在仓库根 data/，模型在 models/：
    data/normal/     学习采到的正常样本（建库输入，每次学习前清空）
    data/anomaly/    异常归档（待确认 / 停机 / 误报）
    data/HB_APP/     视频抽帧批次（体检台挑样本，tools/curate_*.py 用）
    models/cur_feat.npz   当前生效的 normal bank
"""

import logging
import sys
import threading
from pathlib import Path
from queue import Queue

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline import device
from pipeline.dispatch import Dispatcher
from pipeline.worker import InferWorker

logger = logging.getLogger(__name__)

DATA_DIR = REPO_ROOT / "data"
BANK_PATH = REPO_ROOT / "models" / "cur_feat.npz"  # 当前学习特征库


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def setup_monitors(event_queue):
    """组装 GPIO 监听：出发位 / 停车位 / 学习按钮。

    device.py 只提供监听原语；设备自检跑通过才上生产，这里不做检查。
    """
    device.setup_gpio()
    device.start_position_monitor(event_queue)
    threading.Thread(
        target=device.monitor_learn_button, args=(event_queue,), daemon=True
    ).start()
    logger.info("GPIO 监听已启动（出发位 / 停车位 / 学习按钮）")


def main():
    setup_logging()

    events = Queue()  # GPIO 监听的事件都进这里，dispatch 每拍非阻塞取出
    worker = InferWorker(bank_path=BANK_PATH, data_dir=DATA_DIR)
    dispatcher = Dispatcher(worker, events, DATA_DIR)

    worker.start()
    setup_monitors(events)
    worker.switch("inspect")  # 上电即进入检测；bank 不存在时推理线程会通知

    try:
        dispatcher.run()
    except KeyboardInterrupt:
        logger.info("收到 Ctrl-C，开始收尾")
    finally:
        dispatcher.close()  # 停推理线程、释放相机
        device.cleanup_gpio()
        logger.info("已退出")


if __name__ == "__main__":
    main()
