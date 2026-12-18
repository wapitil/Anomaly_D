"""板端与服务器的 HTTP 通信；接口地址来自 config，字段名遵循织网机 EfficientAD v1 协议。

- ensure_bound(): 启动阶段阻塞等前端绑定 MAC（main 调用）
- post_alarm(): 异常上报（event_id 幂等）
- post_status(): 学习/检测状态上报（learning / detecting / idle）
- poll(): 1 秒轮询，按 command_seq 去重，命令转成事件塞进队列

所有请求用 MAC 作身份，由板端主动发起；失败只记日志，不影响检测主链路。
协议字段名写死在本文件（协议不会变），地址和路径放 config（部署相关）。
"""

import hashlib
import json
import logging
import threading
from collections import deque
import os
import re
import socket
import subprocess
import time
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

# 服务器命令 → dispatcher 认识的事件（与 GPIO 按钮同一套中文字符串）
COMMAND_EVENT = {
    "false_alarm": "误报",
    "timeout": "超时",
    "stop": "停机",
    "resume": "复机",
}


@lru_cache(maxsize=1)
def _device_id():
    path = Path('/sys/class/socinfo/soc_uid')
    try:
        uid = path.read_text(encoding='ascii').strip().lower()
    except (OSError, UnicodeError) as exc:
        raise RuntimeError(f'无法读取设备身份 {path}') from exc
    if not re.fullmatch(r'0x[0-9a-f]{32}', uid) or uid[2:] in ('0' * 32, 'f' * 32):
        raise RuntimeError(f'{path} 无效：需要 0x 和 32 位十六进制数，不能全零或全 F')
    return hashlib.sha256(uid.encode('ascii')).hexdigest()


def _valid_mac(addr):
    return (re.fullmatch(r"(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}", addr)
            and addr != "00:00:00:00:00:00" and not (int(addr[:2], 16) & 1))


@lru_cache(maxsize=1)
def _mac():
    """只缓存成功读取的 eth0 永久地址。"""
    try:
        output = subprocess.check_output(
            ["/usr/sbin/ethtool", "-P", "eth0"], timeout=3,
            stderr=subprocess.DEVNULL, encoding="ascii",
        ).strip()
        label, _, addr = output.partition(": ")
        if label == "Permanent address" and _valid_mac(addr):
            return addr.lower()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pass
    iface = Path("/sys/class/net/eth0")
    try:
        if (iface / "addr_assign_type").read_text().strip() == "0":
            addr = (iface / "address").read_text().strip()
            if _valid_mac(addr):
                return addr.lower()
    except (OSError, UnicodeError):
        pass
    return ""


def _headers():
    key = os.environ.get("ANOMALY_DEVICE_KEY", "").strip()
    return {"X-Device-Key": key} if key else {}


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
    """返回等待原因、机台号、名称，绑定成功时原因为空。"""
    server = config["server"]
    try:
        resp = requests.post(
            server["base_url"] + server["register_path"],
            json={"device_id": _device_id(), "mac": _mac(), "ip": _ip(config)},
            headers=_headers(), allow_redirects=False,
            timeout=server["timeout"],
        )
    except requests.exceptions.SSLError:
        return '注册证书错误', None, None
    except (requests.ConnectionError, requests.Timeout):
        return "注册网络请求失败", None, None
    except requests.RequestException:
        return '注册请求无效', None, None
    if resp.status_code in (401, 403):
        return "注册鉴权被拒绝", None, None
    if not 200 <= resp.status_code < 300:
        return f"注册 HTTP 错误 {resp.status_code}", None, None
    try:
        data = resp.json()
    except ValueError:
        return "注册响应不是有效 JSON", None, None
    if not isinstance(data, dict):
        return "注册响应格式错误", None, None
    if data.get("code") in (401, 403, "401", "403"):
        return "注册鉴权被拒绝", None, None
    if type(data.get('code')) is not int or data['code'] != 0 or type(data.get('bound')) is not bool:
        return "注册业务错误或缺少绑定状态", None, None
    if data.get("device_id") != _device_id():
        return "注册响应缺少设备编号或编号不符", None, None
    if not data["bound"]:
        return "机台尚未绑定", None, None
    mid = data.get("machine_id")
    if type(mid) is not int or not 1 <= mid <= 999:
        return "注册机台号无效", None, None
    return None, str(mid) if mid else None, data.get("machine_name")


def ensure_bound(config):
    """启动时先校验硬件身份，再等待前端绑定机台号。

    运行时保存绑定机台号，用于核对轮询响应。
    """
    server = config["server"]
    logger.info("[网络] 等待前端绑定（设备=%s IP=%s）", _device_id()[:12], _ip(config))
    last_log = float("-inf")
    while True:
        reason, mid, name = _register(config)
        journal = config.journal
        cached = journal.data['mid']
        if server.get('machine_id') and str(server['machine_id']) != (mid or cached):
            journal.reject('配置机台不符')
        if reason is None:
            journal.bind(mid)
            server.update(machine_id=mid, machine_name=name)
            logger.info("[网络] 已绑定机台: %s (%s)", name, mid)
            return mid
        if reason == '注册网络请求失败' and cached and journal.data['valid']:
            server.update(machine_id=cached)
            logger.warning('服务不可达，仅使用已确认的本机绑定进行本地检测')
            return cached
        if cached and reason != '注册网络请求失败':
            journal.reject(reason)
        now = time.monotonic()
        if now - last_log >= 60:
            logger.warning("[网络] %s，等待重试", reason)
            last_log = now
        time.sleep(float(server["poll_interval"]))


def _check_auth(config, response):
    if not hasattr(config, 'journal'):
        return
    if response.status_code in (401, 403):
        config.journal.reject('设备鉴权被拒绝')
    if 200 <= response.status_code < 300:
        body = response.json()
        if isinstance(body, dict) and str(body.get('code')) in ('401', '403'):
            config.journal.reject('业务鉴权被拒绝')


def post_alarm(config, image, captured_at=None, *, event_id=None, current=None, pending=None, metadata=None):
    """同一异常的重试沿用首次事件号。"""
    server = config["server"]
    data = {
        "event_id": event_id or uuid.uuid4().hex,
        "captured_at": captured_at or datetime.now().isoformat(timespec="seconds"),
    }
    stream = None
    try:
        data["device_id"] = _device_id()
        data["mac"] = _mac()
        data["ip"] = _ip(config)
        data["machine_id"] = server["machine_id"]
        if metadata and "detect_roi" in metadata:
            for field in ("detect_roi", "defect_boxes"):
                data[field] = json.dumps(metadata[field])
        stream = open(image, "rb")
        if current is not None and not current():
            return False
        resp = requests.post(
            server["base_url"] + server["report_path"],
            headers=_headers(), allow_redirects=False,
            data=data,
            files={"image": stream},
            timeout=server["timeout"],
        )
        _check_auth(config, resp)
        ok = 200 <= resp.status_code < 300
        if ok:
            body = resp.json()
            ok = (isinstance(body, dict) and body.get("code") == 0
                  and str(body.get("machine_id")) == str(server["machine_id"])
                  and body.get("event_id") == data["event_id"] and bool(body.get("alarm_id")))
            if ok and pending is not None:
                pending["alarm_id"] = body["alarm_id"]
        if ok:
            logger.info("[上报] 异常图片已提交: %s", Path(image).name)
        else:
            logger.error(
                "[上报] 异常图片提交失败: HTTP %s %s",
                resp.status_code, resp.text[:200],
            )
        return ok
    except (requests.RequestException, OSError) as exc:
        logger.error("[上报] 异常图片提交失败：%s", exc)
        return False
    finally:
        if stream is not None:
            stream.close()


class Preview:
    def __init__(self, config):
        self.config = config
        self.latest = deque(maxlen=1)
        self.signal = threading.Event()
        self.closed = False
        self.reset()
        threading.Thread(target=self._run, daemon=True, name='preview').start()

    def reset(self, start=None):
        self.start = start
        self.latest.clear()
        self.slots = deque((1, 6, 11))

    def offer(self, result):
        if self.start is None:
            return
        tick = result['capture_tick']
        elapsed = tick - self.start
        while self.slots and elapsed >= self.slots[0]:
            slot = self.slots.popleft()
            if elapsed < slot + 1:
                self.latest.append((self.start, tick, result['captured_at'], result['detect_roi'], result['jpeg']))
                self.signal.set()

    def close(self):
        self.closed = True
        self.reset()
        self.signal.set()

    def _run(self):
        while not self.closed:
            self.signal.wait()
            self.signal.clear()
            try:
                item = self.latest.pop()
            except IndexError:
                continue
            try:
                self.send(item)
            except Exception:
                logger.warning('[预览] 本帧上传失败，已丢弃', exc_info=True)

    def send(self, item):
        start, tick, captured, roi, jpeg = item
        cfg = self.config
        server = cfg['server']
        data = dict(device_id=_device_id(), machine_id=server['machine_id'], ip=_ip(cfg),
                    captured_at=captured, detect_roi=json.dumps(roi))
        if (self.closed or self.start != start or self.latest or time.monotonic() - tick >= 3
                or not cfg.journal.online or not cfg.journal.data['valid']):
            return
        return requests.post(server['base_url'] + '/api/v1/weaving/preview', data=data,
                             headers=_headers(), files={'image': ('frame.jpg', jpeg, 'image/jpeg')},
                             timeout=(0.5, 1), allow_redirects=False)


def post_status(config, status):
    """上报学习/检测状态：learning / detecting / idle。"""
    server = config["server"]
    try:
        resp = requests.post(
            server["base_url"] + server["status_path"],
            headers=_headers(), allow_redirects=False,
            json={"device_id": _device_id(), "mac": _mac(), "ip": _ip(config), "status": status, "machine_id": int(server["machine_id"])},
            timeout=server["timeout"],
        )
        _check_auth(config, resp)
        if not 200 <= resp.status_code < 300:
            logger.warning(
                "[状态] 上报 %s 失败: HTTP %s %s",
                status, resp.status_code, resp.text[:200],
            )
            return False
        body = resp.json()
        return isinstance(body, dict) and body.get("code") == 0 and str(body.get("machine_id")) == str(server["machine_id"])
    except (requests.RequestException, OSError) as exc:
        logger.warning("[状态] 上报失败：%s", exc)
        return False


def fetch_command(config):
    """询问服务器命令，返回 (command, seq)；无命令或失败返回 (None, None)。"""
    server = config["server"]
    try:
        resp = requests.get(
            server["base_url"] + server["command_path"],
            headers=_headers(), allow_redirects=False,
            params={"device_id": _device_id(), "mac": _mac(), "ip": _ip(config)},
            timeout=server["timeout"],
        )
        if not 200 <= resp.status_code < 300:
            if hasattr(config, 'journal'):
                config.journal.reject(f'轮询失败 HTTP {resp.status_code}')
            return None, None
        data = resp.json()
        mid = server.get("machine_id")
        if (not isinstance(data, dict) or data.get("code") != 0
                or data.get("bound") is not True or not mid
                or str(data.get("machine_id")) != str(mid)
                or data.get("device_id") != _device_id()):
            if hasattr(config, 'journal'):
                config.journal.reject('轮询绑定无效')
            return None, None
        seq = data.get("command_seq")
        if type(seq) is not int or seq < 0:
            if hasattr(config, 'journal'):
                config.journal.reject('命令序号无效')
            return None, None
        if hasattr(config, 'journal') and data.get('command') != 'none' and (
                not seq or not all(isinstance(data.get(k), str) and data[k].strip()
                                   for k in ('alarm_id', 'event_id'))):
            config.journal.reject('命令缺少关联单号')
        if hasattr(config, 'journal') and (type(data.get('output_executed')) is not bool
                or data.get('command') not in (*COMMAND_EVENT, 'none')
                or (data.get('command') == 'stop') != (data.get('status') == 'stopped')):
            config.journal.reject('命令状态无效')
        return data, seq
    except (requests.exceptions.SSLError, ValueError):
        if hasattr(config, 'journal'):
            config.journal.reject('轮询证书或响应无效')
        return None, None
    except (requests.RequestException, OSError, ValueError):
        return None, None


def query_alarm_history(config, start_time=None, *, end_time=None, status=None,
                        exclude_false_alarm=None, sort=None, page=None, page_size=None):
    """查询本机一页报警历史，起止时间可省略或传时间字符串、10/13 位整数时间戳。"""
    for field, value in (("start_time", start_time), ("end_time", end_time)):
        if value is None or (isinstance(value, str) and value.strip()):
            continue
        if type(value) is int and (10**9 <= value < 10**10 or 10**12 <= value < 10**13):
            continue
        raise ValueError(f"{field} 必须是非空时间字符串或 10/13 位整数时间戳")
    if exclude_false_alarm is not None and not isinstance(exclude_false_alarm, bool):
        raise ValueError("exclude_false_alarm 必须是布尔值")
    for value in (page, page_size):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("page 和 page_size 必须是正整数")
    if page_size is not None and page_size > 500:
        raise ValueError("page_size 不能超过 500")
    if sort is not None and sort not in ("asc", "desc"):
        raise ValueError("sort 必须是 asc 或 desc")
    server = config["server"]
    if not server.get("machine_id"):
        raise ValueError("设备未绑定")
    params = {"machine_id": server["machine_id"], "device_id": _device_id(), "ip": _ip(config), "start_time": start_time, "end_time": end_time,
              "status": status, "sort": sort, "page": page, "page_size": page_size}
    if exclude_false_alarm is not None:
        params["exclude_false_alarm"] = str(exclude_false_alarm).lower()
    resp = requests.get(
        server["base_url"] + "/api/v1/weaving/alarms/history",
        params=params, headers=_headers(), allow_redirects=False, timeout=server["timeout"],
    )
    if not 200 <= resp.status_code < 300:
        raise requests.HTTPError(f"报警历史 HTTP {resp.status_code}", response=resp)
    data = resp.json()
    if not isinstance(data, dict) or data.get("code") != 0:
        raise ValueError("报警历史业务错误或缺少成功码")
    fields = {"summary": dict, "pagination": dict, "alarms": list}
    if not all(isinstance(data.get(k), t) for k, t in fields.items()):
        raise ValueError("报警历史 summary/pagination/alarms 缺失或类型错误")
    return {k: data[k] for k in fields}


def post_output(config, key):
    server = config["server"]
    device, mid, seq, alarm, event = key
    try:
        response = requests.post(server["base_url"] + "/api/v1/weaving/command/ack",
            headers=_headers(), allow_redirects=False, timeout=server["timeout"],
            json=dict(device_id=device, machine_id=mid, command_seq=seq,
                      alarm_id=alarm, event_id=event, output_executed=True))
        _check_auth(config, response)
        if 200 <= response.status_code < 300:
            body = response.json()
            return isinstance(body, dict) and body.get("code") == 0 and body.get("output_executed") is True
    except (requests.RequestException, OSError, ValueError):
        logger.warning("输出回执发送失败，等待重试")
    return False


def poll(config, events):
    """未确认的输出重投，由调度器按执行结果去重。"""
    interval = float(config["server"]["poll_interval"])
    while True:
        journal = config.journal
        if not journal.online:
            reason, mid, _ = _register(config)
            if reason == '注册网络请求失败':
                time.sleep(interval)
                continue
            if reason:
                journal.reject(reason)
            if mid != journal.data['mid'] or not journal.data['valid']:
                journal.reject('重连身份不符')
        requested = time.monotonic()
        data, seq = fetch_command(config)
        if data is not None:
            journal.online = journal.data['valid']
        if data is not None and data.get('event_id') in journal.data['alarms']:
            journal.receipt(data['event_id'], data.get('alarm_id'))
        if data is not None and data.get('output_executed') is True and journal.data['executed'] == [
                data['device_id'], int(data['machine_id']), seq, data.get('alarm_id'), data.get('event_id')]:
            with journal.lock:
                if journal.data['executed'] and journal.data['executed'][2] == seq:
                    journal.update(ack=False)
        if data is None:
            journal.online = False
        elif seq and (data.get('output_executed') is False or
                      (data.get('command') == 'stop' and not journal.data['stop'])):
            if data.get('command') == 'resume' and data.get('status') != 'detecting':
                journal.reject('复机状态无效')
            command = data.get("command")
            event = COMMAND_EVENT.get(command) if isinstance(command, str) else None
            if event and all(isinstance(data.get(k), str) and data[k].strip() for k in ("alarm_id", "event_id")):
                key = (data["device_id"], int(data["machine_id"]), seq, data["alarm_id"], data["event_id"])
                events.put((event, requested, key))
        time.sleep(interval)
