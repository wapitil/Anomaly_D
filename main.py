"""板端生产入口：装配配置、GPIO、推理线程和调度器。

    python3 main.py
    python3 main.py --preset lights_on     # 临时切换相机参数预设
    python3 main.py --config config/pipeline.json

参数都在 config/pipeline.json；灯光/曝光用 preset 表示，可直接编辑该文件新增预设。
"""

import argparse
import logging
import os
import sys
import threading
from pathlib import Path
from queue import Queue

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy import device_gpio as gpio
from deploy.config import load_config
from deploy.version import read_version
from deploy.run_dispatch import Dispatcher
from deploy.run_worker import InferWorker

logger = logging.getLogger(__name__)


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args():
    parser = argparse.ArgumentParser(description="EfficientAD 布面检测生产入口")
    parser.add_argument("--config", type=Path, default=None, help="配置文件路径")
    parser.add_argument("--preset", type=str, default=None, help="相机参数预设名")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging()

    if args.preset:
        os.environ["ANOMALY_PRESET"] = args.preset
    config = load_config(args.config)
    logger.info("版本: %s", read_version(ROOT))
    logger.info("配置已加载: %s", config.path)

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
    logger.info("GPIO 监听已启动（出发位 / 停车位 / 学习按钮）")

    worker.switch("inspect")
    try:
        dispatcher.run()
    except KeyboardInterrupt:
        logger.info("收到 Ctrl-C，开始收尾")
    finally:
        dispatcher.close()
        gpio.alarm_off(pins["alarm_pin"])
        gpio.cleanup()
        logger.info("已退出")


if __name__ == "__main__":
    main()
