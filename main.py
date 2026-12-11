"""板端生产入口：装配配置、GPIO、推理线程和调度器。

    python3 main.py
    python3 main.py --config config/pipeline.json

参数都在 config/pipeline.json。
"""

import argparse
import copy
import logging
import logging.handlers
import sys
import threading
from pathlib import Path
from queue import Queue

import uplink

from config import load_config
from device import device_gpio as gpio
from run_dispatch import Dispatcher
from run_worker import InferWorker

logger = logging.getLogger(__name__)


class WorkerConsoleFilter(logging.Filter):
    """控制台只保留工人需要的主线信息，详细记录写入文件。"""

    INFO_PREFIXES = (
        "[系统]",
        "[状态]",
        "[检测]",
        "[采集]",
        "[测试]",
        "[网络] 等待前端绑定",
    )

    def filter(self, record):
        if record.levelno >= logging.WARNING:
            return True
        message = record.getMessage()
        return any(message.startswith(prefix) for prefix in self.INFO_PREFIXES)


class WorkerConsoleFormatter(logging.Formatter):
    """控制台异常只显示一行，完整堆栈保留在文件日志。"""

    def format(self, record):
        if record.exc_info:
            record = copy.copy(record)
            record.exc_info = None
            record.exc_text = None
        return super().format(record)


def setup_logging(root: Path):
    """控制台只显示主线（INFO+），文件记录全部细节（DEBUG+）。

    文件按天轮转保留 10 天；控制台过滤装配细节。
    """
    root.joinpath("logs").mkdir(exist_ok=True)
    file_fmt = logging.Formatter(
        "%(asctime)s %(levelname)-7s [%(name)s] %(message)s", "%H:%M:%S"
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(WorkerConsoleFormatter(
        "%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"
    ))
    console.addFilter(WorkerConsoleFilter())
    file_handler = logging.handlers.TimedRotatingFileHandler(
        root / "logs" / "run.log", when="midnight", backupCount=10, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(file_fmt)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    root_logger.addHandler(console)
    root_logger.addHandler(file_handler)


def parse_args():
    parser = argparse.ArgumentParser(description="EfficientAD 布面检测生产入口")
    parser.add_argument("--config", type=Path, default=None, help="配置文件路径")
    return parser.parse_args()


def main():
    ROOT = Path(__file__).resolve().parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    args = parse_args()
    setup_logging(ROOT)

    config = load_config(args.config)
    logger.debug("配置已加载: %s", config.path)

    # 绑定是第一步：绑不上就停在这里，不装配检测、不开始检测
    try:
        uplink.ensure_bound(config)
    except KeyboardInterrupt:
        logger.info("[系统] 已退出（尚未开始检测）")
        return

    events = Queue()
    worker = InferWorker(config, ROOT)
    dispatcher = Dispatcher(worker, events, config, ROOT)

    worker.start()

    pins = config["gpio"]
    gpio.setup(pins)
    gpio.start_position_monitor(events, pins)
    threading.Thread(
        target=gpio.monitor_learn_button,
        args=(events, pins["learn_pin"]),
        daemon=True,
    ).start()
    logger.debug("GPIO 监听已启动（出发位 / 停车位 / 学习按钮）")

    threading.Thread(
        target=uplink.poll, args=(config, events), daemon=True
    ).start()
    logger.debug("服务器轮询已启动")

    worker.switch("inspect")  # 默认进入检测模式
    try:
        dispatcher.run()
    except KeyboardInterrupt:
        logger.info("[系统] 收到 Ctrl-C，正在退出")
    finally:
        dispatcher.close()
        gpio.alarm_off(pins["alarm_pin"])
        gpio.cleanup()
        logger.info("[系统] 已退出")


if __name__ == "__main__":
    main()
