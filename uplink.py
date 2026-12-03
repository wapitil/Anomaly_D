"""板端与服务器的 HTTP 通信；地址与字段名来自 config。

- post(): 上报事件（POST，可带图片）
- fetch_command(): 询问本机待执行命令（GET）
- poll(): 轮询线程主循环，把命令转成事件塞进队列（与 GPIO 按钮同一个队列）
- 绑定：机台号不进配置文件，启动时上报 MAC/IP 等前端绑定，结果存 data/machine_id

所有请求都由板端主动发起；失败只记日志返回 None/False，不影响检测主链路。
"""

import logging
import socket
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)


def _mac():
    """本机 MAC；取第一个非回环网卡，失败退回 uuid。"""
    try:
        for iface in sorted(Path("/sys/class/net").iterdir()):
            if iface.name == "lo":
                continue
            addr = (iface / "address").read_text().strip()
            if addr and addr != "00:00:00:00:00:00":
                return addr
    except OSError:
        pass
    return "{:012x}".format(uuid.getnode())


def _ip(config):
    """本机在通往服务器路径上的内网 IP；断网返回空串。"""
    host = urlparse(config["server"]["base_url"]).hostname or "8.8.8.8"
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect((host, 80))
        return sock.getsockname()[0]
    except OSError:
        return ""
    finally:
        sock.close()


def _register(config):
    """上报 MAC/IP 请求绑定；已绑定时返回机台号，未绑或失败返回 None。"""
    server = config["server"]
    try:
        resp = requests.post(
            server["base_url"] + server["register_path"],
            json={"mac": _mac(), "ip": _ip(config)},
            timeout=server["timeout"],
        )
        resp.raise_for_status()
        data = resp.json()
        mid = data.get(server["machine_field"])
        return str(mid) if mid else None
    except (requests.RequestException, ValueError):
        return None


def _ensure_machine_id(config):
    """确保运行时配置里有 machine_id。

    优先级：本地缓存 data/machine_id > 上报 MAC/IP 等前端绑定。
    机台号不进配置文件，绑定结果写回运行时配置与本地缓存。
    """
    server = config["server"]
    cache = config.resolve(config["paths"]["data_dir"]) / "machine_id"
    if cache.exists():
        mid = cache.read_text().strip()
        if mid:
            config.data["server"]["machine_id"] = mid
            logger.debug("[网络] 读取已绑定机台号: %s", mid)
            return mid
    while True:
        mid = _register(config)
        if mid:
            config.data["server"]["machine_id"] = mid
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(mid)
            logger.info("[网络] 前端已绑定机台号: %s", mid)
            return mid
        logger.debug("[网络] 等待前端绑定机台号（MAC=%s IP=%s）", _mac(), _ip(config))
        time.sleep(float(server["poll_interval"]))


def post(config, kind, image=None, **fields):
    """上报一条事件到服务器；成功返回 True，失败只记日志返回 False。"""
    server = config["server"]
    if not str(server.get("machine_id", "")).strip():
        logger.warning("[上报] 机台号未绑定，跳过本次上报")
        return False
    data = {
        server["machine_field"]: server["machine_id"],
        server["kind_field"]: kind,
        **fields,
    }
    files = {server["image_field"]: open(image, "rb")} if image else None
    try:
        resp = requests.post(
            server["base_url"] + server["report_path"],
            data=data,
            files=files,
            timeout=server["timeout"],
        )
        ok = 200 <= resp.status_code < 300
        if not ok:
            logger.warning("[上报] 服务器返回 %s", resp.status_code)
        return ok
    except requests.RequestException as exc:
        logger.warning("[上报] 请求失败: %s", exc)
        return False
    finally:
        if files:
            files[server["image_field"]].close()


def fetch_command(config):
    """向服务器询问本机待执行命令。

    没有命令、网络失败都返回 None——问不到就当没有，下一秒再问。
    """
    server = config["server"]
    try:
        resp = requests.get(
            server["base_url"] + server["command_path"],
            params={server["machine_field"]: server.get("machine_id", "")},
            timeout=server["timeout"],
        )
        resp.raise_for_status()
        data = resp.json()
        return data if data else None
    except (requests.RequestException, ValueError):
        return None


def poll(config, events):
    """轮询线程主循环。

    先确保机台号（未绑定时阻塞等待前端绑定），再按 poll_interval
    间隔反复询问服务器命令；收到的命令转成事件字符串塞进 events——
    与 GPIO 按钮走同一条队列，Dispatcher 当成普通按钮处理。
    """
    server = config["server"]
    interval = float(server["poll_interval"])
    cmd_field = server["cmd_field"]
    _ensure_machine_id(config)
    while True:
        cmd = fetch_command(config)
        if cmd and cmd.get(cmd_field):
            logger.info("[网络] 收到服务器命令: %s", cmd[cmd_field])
            events.put(cmd[cmd_field])
        time.sleep(interval)
