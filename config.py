"""配置加载与路径解析。

生产参数全部集中在 config/pipeline.json。
"""

import json
import logging
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_PATH = ROOT / "config" / "pipeline.json"

LOG = logging.getLogger(__name__)



class Config:
    def __init__(self, data, path):
        self.data = data
        self.path = path

    def __getitem__(self, key):
        return self.data[key]

    def get(self, key, default=None):
        return self.data.get(key, default)

    def resolve(self, value):
        path = Path(value)
        return path if path.is_absolute() else ROOT / path


REQUIRED_KEYS = {
    "camera": ("device", "width", "height", "fps"),
    "model": ("bin", "constants"),
    "detect": ("threshold",),
    "gpio": ("learn_pin", "start_pin", "stop_pin", "alarm_pin"),
    "paths": ("data_dir",),
    "timing": ("tick", "beat", "frame_interval"),
    "server": (
        "base_url", "register_path", "report_path", "command_path",
        "machine_field", "kind_field", "image_field", "cmd_field",
        "timeout", "poll_interval",
    ),
}


def _validate(data):
    """加载时一次性校验必填键，缺失直接报错并指出缺什么。"""
    missing = []
    for section, keys in REQUIRED_KEYS.items():
        block = data.get(section)
        if not isinstance(block, dict):
            missing.append(section + "（整段缺失）")
            continue
        for key in keys:
            if key not in block:
                missing.append(f"{section}.{key}")
    if missing:
        raise KeyError("配置缺少必填项: " + ", ".join(missing))


def load_config(path=None):
    """读取 JSON 配置并校验；相对路径按仓库根解析。"""
    config_path = Path(path or os.environ.get("ANOMALY_CONFIG", DEFAULT_PATH))
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    data = json.loads(config_path.read_text(encoding="utf-8"))
    _validate(data)
    return Config(data, config_path)
