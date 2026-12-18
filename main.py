"""板端生产入口：装配配置、GPIO、推理线程和调度器。

    python3 main.py
    python3 main.py --config config/pipeline.json

参数都在 config/pipeline.json。
"""

import argparse
import copy
import logging
import sys
import threading
from datetime import date
from pathlib import Path
from queue import Queue

import uplink
from recovery import Journal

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
    """控制台只显示消息，异常不打印完整堆栈。"""

    def format(self, record):
        if record.exc_info:
            record = copy.copy(record)
            record.exc_info = None
            record.exc_text = None
        message = record.getMessage()
        if record.levelno >= logging.WARNING:
            return f"{record.levelname} {message}"
        return message


class DailyFileHandler(logging.FileHandler):
    """按日期写入 logs/YYYY-MM-DD.log，保留最近 10 天。"""

    def __init__(self, directory, backup_count=10):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.backup_count = backup_count
        self.day = date.today()
        super().__init__(self._path(), mode="a", encoding="utf-8", delay=True)

    def _path(self):
        return self.directory / f"{self.day.isoformat()}.log"

    def emit(self, record):
        today = date.today()
        if today != self.day:
            self.close()
            self.day = today
            self.baseFilename = str(self._path())
            self._open()
            self._cleanup()
        super().emit(record)

    def _cleanup(self):
        if self.backup_count <= 0:
            return
        files = sorted(self.directory.glob("????-??-??.log"))
        for path in files[: -self.backup_count]:
            path.unlink(missing_ok=True)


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
    console.setFormatter(WorkerConsoleFormatter())
    console.addFilter(WorkerConsoleFilter())
    file_handler = DailyFileHandler(root / "logs", backup_count=10)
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

    pins = config['gpio']
    gpio.setup(pins)
    try:
        directory = (Path.home() / '.local/state/weaving').resolve()
        if directory.is_relative_to('/tmp') or directory.is_relative_to('/var/tmp'):
            raise RuntimeError('禁止将生产状态保存在临时目录')
        config.journal = journal = Journal(directory, uplink._device_id(), config['server']['base_url'])
        uplink.ensure_bound(config)
        if journal.online:
            data, seq = uplink.fetch_command(config)
            if data is None:
                raise RuntimeError('启动时无法核对停机状态，保持保护输出')
            if data.get('command') == 'stop' or data.get('status') == 'stopped':
                journal.restore_stop(data, seq)
        if journal.data['stop'] is None:
            gpio.alarm_off(pins['alarm_pin'])
    except KeyboardInterrupt:
        logger.info("[系统] 已退出（尚未开始检测）")
        return

    events = Queue()
    worker = InferWorker(config, ROOT)
    dispatcher = Dispatcher(worker, events, config, ROOT)

    worker.start()

    gpio.start_position_monitor(events, pins)
    threading.Thread(
        target=gpio.monitor_learn_button,
        args=(events, pins["learn_pin"]),
        daemon=True,
    ).start()
    logger.debug("GPIO 监听已启动（出发位 / 学习按钮）")

    poller = threading.Thread(
        target=uplink.poll, args=(config, events), daemon=True
    )
    poller.start()
    dispatcher.poller = poller
    logger.debug("服务器轮询已启动")

    if dispatcher.phase != 'stop':
        worker.switch('inspect')
    try:
        dispatcher.run()
    except KeyboardInterrupt:
        logger.info("[系统] 收到 Ctrl-C，正在退出")
    except Exception:
        dispatcher.phase = 'stop'
        gpio.alarm_on(pins['alarm_pin'])
        raise
    finally:
        dispatcher.close()
        if dispatcher.phase != 'stop' and journal.data['valid'] and not journal.failed and not journal.data['stop']:
            gpio.cleanup()
        logger.info("[系统] 已退出")


if __name__ == "__main__":
    main()
