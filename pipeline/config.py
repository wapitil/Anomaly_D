"""配置加载、路径解析和相机参数预设。

生产参数全部集中在 config/pipeline.json；灯光/曝光通过 preset 切换，
可以用环境变量 ANOMALY_PRESET 或命令行 --preset 覆盖，不需要改代码。
"""

import json
import logging
import os
from pathlib import Path

from pipeline import camera

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "config" / "pipeline.json"

LOG = logging.getLogger(__name__)

# 必须先写曝光模式，再写曝光时间和增益
CONTROL_ORDER = (
    "auto_exposure",
    "exposure_time_absolute",
    "gain",
    "white_balance_automatic",
    "power_line_frequency",
)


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


def load_config(path=None):
    """读取 JSON 配置；相对路径按仓库根解析。"""
    config_path = Path(path or os.environ.get("ANOMALY_CONFIG", DEFAULT_PATH))
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    return Config(json.loads(config_path.read_text(encoding="utf-8")), config_path)


def active_preset(config):
    """返回 (名称, 控制项字典)；环境变量优先于配置文件。"""
    camera_cfg = config["camera"]
    name = os.environ.get("ANOMALY_PRESET") or camera_cfg.get("preset")
    presets = camera_cfg.get("presets", {})
    if name not in presets:
        raise KeyError(f"unknown camera preset: {name}; available: {sorted(presets)}")
    return name, presets[name]


def apply_camera_preset(device, controls):
    """把预设写进相机，返回 (写入值, 问题列表)。

    复用 camera.py 的量程解析和读回校验；读不回的控制项不算生效。
    """
    ranges = camera.ctrl_ranges(device)
    order = [name for name in CONTROL_ORDER if name in controls]
    order += [name for name in controls if name not in order]
    written, issues = {}, []
    for name in order:
        want = int(controls[name])
        value = camera.clamp_ctrl(want, ranges.get(name))
        camera.set_ctrl(device, name, value)
        got = camera.read_ctrl(device, name)
        if value != want:
            issues.append(f"{name}(超量程，按 {value} 写入)")
        elif got is None:
            issues.append(f"{name}(写入后读不回，未确认)")
        elif got != value:
            issues.append(f"{name}(想 {value}，实际 {got})")
        else:
            written[name] = value
    if issues:
        LOG.warning("相机预设写入问题: %s", "; ".join(issues))
    return written, issues


def open_camera(config):
    """按配置打开 MJPG 流；控制项在起流前写入。"""
    camera_cfg = config["camera"]
    name, controls = active_preset(config)

    def prepare():
        apply_camera_preset(camera_cfg["device"], controls)

    stream = camera.RawMjpegStream(
        str(camera_cfg["device"]),
        width=int(camera_cfg["width"]),
        height=int(camera_cfg["height"]),
        fps=int(camera_cfg["fps"]),
    )
    stream.configure(
        int(camera_cfg["width"]),
        int(camera_cfg["height"]),
        int(camera_cfg["fps"]),
        prepare=prepare,
    )
    LOG.info("相机已打开，预设=%s，设备=%s", name, camera_cfg["device"])
    return stream, name
