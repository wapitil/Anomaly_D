"""板端与服务器的 HTTP 通信；接口地址来自 config，字段名遵循织网机 EfficientAD v1 协议。

- ensure_bound(): 启动阶段阻塞等前端绑定 MAC（main 调用）
- post_alarm(): 异常上报（event_id 幂等）
- post_status(): 学习/检测状态上报（learning / detecting / idle）
- poll(): 1 秒轮询，按 command_seq 去重，命令转成事件塞进队列

所有请求用 MAC 作身份，由板端主动发起；失败只记日志，不影响检测主链路。
协议字段名写死在本文件（协议不会变），地址和路径放 config（部署相关）。
"""

import logging
import socket
import time
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

# 服务器命令 → dispatcher 认识的事件（与 GPIO 按钮同一套中文字符串）
# false_alarm/resume 都回到"复机"（续检），区别由 dispatcher 按当前状态处理
COMMAND_EVENT = {
    "false_alarm": "复机",
    "stop": "停机",
    "resume": "复机",
}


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
    """上报 MAC/IP，返回 (bound, machine_id, machine_name)；失败返回 (False, None, None)。"""
    server = config["server"]
    try:
        resp = requests.post(
            server["base_url"] + server["register_path"],
            json={"mac": _mac(), "ip": _ip(config)},
            timeout=server["timeout"],
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != 0:
            return False, None, None
        mid = data.get("machine_id")
        return bool(data.get("bound")), str(mid) if mid else None, data.get("machine_name")
    except (requests.RequestException, ValueError):
        return False, None, None


def ensure_bound(config):
    """启动第一步：等前端把本机 MAC 绑定到机台号；绑不上就一直等。

    机台号由服务器保存，板端只在日志里显示，不作为身份——请求一律用 MAC。
    绑定结果写回运行时配置（仅供日志），不落本地缓存。
    """
    server = config["server"]
    logger.info("[网络] 等待前端绑定（MAC=%s IP=%s）", _mac(), _ip(config))
    while True:
        bound, mid, name = _register(config)
        if bound:
            config.data["server"].update(machine_id=mid, machine_name=name)
            logger.debug("[网络] 已绑定机台: %s (%s)", name, mid)
            return mid
        time.sleep(float(server["poll_interval"]))


def post_alarm(config, image, captured_at=None):
    """上报一张异常图：event_id(UUID) + mac + captured_at(ISO8601) + image。

    成功返回 True；失败只记日志返回 False——证据已落本地，不重试也不丢。
    """
    server = config["server"]
    data = {
        "event_id": uuid.uuid4().hex,
        "mac": _mac(),
        "captured_at": captured_at or datetime.now().isoformat(timespec="seconds"),
    }
    stream = None
    try:
        stream = open(image, "rb")
        resp = requests.post(
            server["base_url"] + server["report_path"],
            data=data,
            files={"image": stream},
            timeout=server["timeout"],
        )
        ok = 200 <= resp.status_code < 300
        if ok:
            logger.info("[上报] 异常图片已提交: %s", Path(image).name)
        else:
            logger.warning(
                "[上报] 异常图片提交失败: HTTP %s %s",
                resp.status_code, resp.text[:200],
            )
        return ok
    except (requests.RequestException, OSError) as exc:
        logger.warning("[上报] 异常图片提交失败：%s", exc)
        return False
    finally:
        if stream is not None:
            stream.close()


def post_status(config, status):
    """上报学习/检测状态：learning / detecting / idle。"""
    server = config["server"]
    try:
        resp = requests.post(
            server["base_url"] + server["status_path"],
            json={"mac": _mac(), "status": status},
            timeout=server["timeout"],
        )
        if not 200 <= resp.status_code < 300:
            logger.warning(
                "[状态] 上报 %s 失败: HTTP %s %s",
                status, resp.status_code, resp.text[:200],
            )
            return False
        return True
    except requests.RequestException as exc:
        logger.warning("[状态] 上报失败：%s", exc)
        return False


def fetch_command(config):
    """询问服务器命令，返回 (command, seq)；无命令或失败返回 (None, None)。"""
    server = config["server"]
    try:
        resp = requests.get(
            server["base_url"] + server["command_path"],
            params={"mac": _mac()},
            timeout=server["timeout"],
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("command"), data.get("command_seq")
    except (requests.RequestException, ValueError):
        return None, None


def poll(config, events):
    """1 秒轮询；命令按 command_seq 去重，只在变化时转成事件塞进 events。

    seq 与上次相同就不重复执行（服务器命令会一直挂着，靠 seq 判断新命令）。
    """
    server = config["server"]
    interval = float(server["poll_interval"])
    last_seq = None
    while True:
        command, seq = fetch_command(config)
        if seq is not None and seq != last_seq:
            last_seq = seq
            event = COMMAND_EVENT.get(command)
            if event:
                logger.info("[网络] 收到命令 %s (seq=%s)", command, seq)
                events.put(event)
        time.sleep(interval)
