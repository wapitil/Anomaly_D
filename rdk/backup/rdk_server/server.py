import argparse
import base64
import fcntl
import json
import logging
import mimetypes
import socket
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib import error, request

import uvicorn
from fastapi import FastAPI, HTTPException

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"  # 数据库、设备身份、日志都放这里
CONFIG_PATH = BASE_DIR / "local_config.json"
DEFAULT_DATABASE_PATH = DATA_DIR / "local.db"
DEFAULT_IDENTITY_PATH = DATA_DIR / "identity.json"

config = {}
config_path = CONFIG_PATH
app = FastAPI(title="RDK Server")
logger = logging.getLogger(__name__)
server_thread = None
command_event_queue = None
identity_refresh_lock = threading.Lock()
state_sync_lock = threading.Lock()


@app.on_event("startup")
def start_app():
    load_config()
    prepare_identity()
    prepare_database()
    start_state_sync_worker()
    start_command_worker()


@app.post("/api/local/detections")
def receive_detection(event: dict):
    """视觉检测到结果后调用这里，本地端决定是否上报总服务器。"""
    defect_name = event.get("defect_name") or ""

    if not defect_name:
        return handle_running_detection()

    return handle_defect_detection(event)


@app.post("/api/local/clear-alarm")
def clear_local_alarm():
    """本地手动清除缺陷锁，用于没有总服务器命令时联调。"""
    with open_database() as conn:
        set_running(conn)
    notify_main_process("复机")

    server_result = safe_report_to_server(
        {
            "device_code": config["device_code"],
            "status": "running",
        }
    )
    return {
        "ok": True,
        "status": "running",
        "reported": is_server_report_ok(server_result),
        "server_response": server_result,
    }


@app.get("/api/local/status")
def show_local_status():
    with open_database() as conn:
        return get_local_state(conn)


def local_device_is_stopped():
    with open_database() as conn:
        return get_local_state(conn)["status"] == "stopped"


@app.post("/api/local/poll-command")
def poll_server_command():
    command = poll_command_once()

    return {
        "ok": True,
        "device_code": config["device_code"],
        "command": command,
    }


def start_command_worker():
    worker = threading.Thread(target=command_worker, daemon=True)
    worker.start()


def start_state_sync_worker():
    worker = threading.Thread(target=state_sync_worker, daemon=True)
    worker.start()


def state_sync_worker():
    if not state_sync_lock.acquire(blocking=False):
        return

    try:
        while True:
            try:
                sync_local_state_to_server()
                return
            except (
                error.URLError,
                error.HTTPError,
                TimeoutError,
                ConnectionError,
                RuntimeError,
            ) as exc:
                logger.warning("本地状态同步失败，稍后重试: %s", exc)
            time.sleep(config.get("poll_seconds", 1))
    finally:
        state_sync_lock.release()


def command_worker():
    while True:
        try:
            poll_command_once()
        except (
            error.URLError,
            error.HTTPError,
            TimeoutError,
            ConnectionError,
            RuntimeError,
        ) as exc:
            logger.warning("总服务器命令轮询失败，稍后重试: %s", exc)
        time.sleep(config.get("poll_seconds", 1))


def poll_command_once():
    command = fetch_server_command()
    handle_server_command(command)
    confirm_server_command(command)
    clear_local_command(command)
    return command


def load_config():
    global config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "database" not in config:
        config["database"] = str(DEFAULT_DATABASE_PATH)
    if "identity" not in config:
        config["identity"] = str(DEFAULT_IDENTITY_PATH)
    validate_config()


def validate_config():
    required_keys = ["server_url", "database", "identity", "host", "port"]
    missing_keys = [key for key in required_keys if key not in config]
    if missing_keys:
        raise ValueError(f"missing local config keys: {', '.join(missing_keys)}")


def prepare_identity():
    """第一次启动时向总服务器注册，之后固定使用本地保存的 device_code。"""
    path = identity_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")

    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        prepare_identity_file(path)


def prepare_identity_file(path):
    hardware_serial = read_hardware_serial()
    if path.is_file():
        identity = json.loads(path.read_text(encoding="utf-8"))
        if identity.get("hardware_serial") == hardware_serial:
            config["device_code"] = identity["device_code"]
            config["device_token"] = identity["device_token"]
            logger.info("已读取本地设备身份: %s", hardware_serial)
            return

    result = register_to_server(hardware_serial)
    identity = {
        "hardware_serial": hardware_serial,
        "device_code": result["device_code"],
        "device_token": result["device_token"],
    }
    save_identity(path, identity)
    config["device_code"] = identity["device_code"]
    config["device_token"] = identity["device_token"]
    logger.info("设备身份已确认: %s", hardware_serial)


def refresh_device_identity(rejected_token):
    with identity_refresh_lock:
        if config.get("device_token") != rejected_token:
            return

        hardware_serial = read_hardware_serial()
        result = register_to_server(hardware_serial)
        identity = {
            "hardware_serial": hardware_serial,
            "device_code": result["device_code"],
            "device_token": result["device_token"],
        }
        save_identity(identity_path(), identity)
        config["device_code"] = identity["device_code"]
        config["device_token"] = identity["device_token"]
        logger.warning("设备身份已自动重新登记: %s", hardware_serial)

    start_state_sync_worker()


def read_hardware_serial():
    serial_paths = [
        Path("/proc/device-tree/serial-number"),
        Path("/sys/firmware/devicetree/base/serial-number"),
    ]
    for serial_path in serial_paths:
        if serial_path.is_file():
            hardware_id = serial_path.read_bytes().decode("utf-8").strip("\x00\n")
            if hardware_id:
                return hardware_id

    raise RuntimeError("没有读取到 RDK 硬件序列号")


def save_identity(path, identity):
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(identity, indent=4), encoding="utf-8")
    temporary_path.replace(path)


def register_to_server(hardware_serial):
    try:
        return request_json(
            "POST",
            f"{config['server_url']}/api/device-register",
            {
                "hardware_serial": hardware_serial,
                "device_id": hardware_serial,
                "hostname": socket.gethostname(),
                "local_port": config["port"],
            },
        )
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"设备注册失败: HTTP {exc.code} {body}") from exc


def open_database():
    return sqlite3.connect(database_path())


def prepare_database():
    database_path().parent.mkdir(parents=True, exist_ok=True)

    with open_database() as conn:
        conn.execute(
            """
            create table if not exists local_device_state (
                device_code text primary key,
                status text not null,
                current_defect text,
                defect_locked integer not null,
                locked_at text,
                last_seen_at text,
                pending_command text,
                updated_at text not null
            )
            """
        )
        conn.execute(
            """
            create table if not exists defect_samples (
                id integer primary key autoincrement,
                device_code text not null,
                defect_name text not null,
                image_path text,
                defects_json text,
                reported integer not null,
                locked integer not null,
                created_at text not null
            )
            """
        )
        save_initial_state(conn)


def save_initial_state(conn):
    conn.execute(
        """
        insert into local_device_state (
            device_code,
            status,
            defect_locked,
            updated_at
        )
        values (?, ?, 0, ?)
        on conflict(device_code) do nothing
        """,
        (config["device_code"], "running", now_text()),
    )


def handle_running_detection():
    with open_database() as conn:
        state = get_local_state(conn)
        if state["defect_locked"]:
            return {
                "ok": True,
                "status": state["status"],
                "locked": True,
                "reported": False,
            }

        set_running(conn)

    server_result = safe_report_to_server(
        {"device_code": config["device_code"], "status": "running"}
    )
    return {
        "ok": True,
        "status": "running",
        "reported": is_server_report_ok(server_result),
        "server_response": server_result,
    }


def handle_defect_detection(event):
    defect_name = event.get("defect_name") or ""
    # 正式检测使用 main.py 记录的异常发生时间，手工测试才使用当前时间。
    defect_at = event.get("detected_at") or now_text()
    with open_database() as conn:
        state = get_local_state(conn)
        if state["defect_locked"]:
            save_defect_sample(conn, event, reported=False, locked=True)
            update_locked_defect(conn)
            return {
                "ok": True,
                "status": state["status"],
                "defect_name": state["current_defect"],
                "locked": True,
                "reported": False,
            }

        save_defect_sample(conn, event, reported=False, locked=False)

    server_result = safe_report_to_server(
        make_defect_report_payload(
            {
                "device_code": config["device_code"],
                "status": "defect",
                "defect_name": defect_name,
                "defect_at": defect_at,
            },
            event,
        )
    )
    with open_database() as conn:
        set_defect(conn, defect_name, defect_at)
        mark_latest_defect_sample_reported(conn, defect_name)

    return {
        "ok": True,
        "status": "defect",
        "defect_name": defect_name,
        "reported": is_server_report_ok(server_result),
        "server_response": server_result,
    }


def sync_local_state_to_server():
    with open_database() as conn:
        state = get_local_state(conn)
        sample = get_latest_defect_sample(conn) if state["defect_locked"] else None

    payload = {
        "device_code": config["device_code"],
        "status": state["status"],
        "state_sync": True,
    }
    if state["defect_locked"]:
        payload["defect_name"] = state["current_defect"] or "布面异常"
        payload["defect_at"] = state["locked_at"] or state["updated_at"]
        if sample:
            payload = make_defect_report_payload(payload, sample)

    result = report_to_server(payload)
    logger.info("本地状态已同步到主服务器: status=%s", payload["status"])
    return result


def make_defect_report_payload(payload, event):
    image_payload = read_defect_image_payload(event.get("image_path") or "")
    if image_payload:
        payload.update(image_payload)
    return payload


def read_defect_image_payload(image_path):
    if not image_path:
        return {}

    path = Path(image_path)
    if not path.exists():
        logger.warning("缺陷图片不存在，跳过上传: %s", path)
        return {}

    image_bytes = path.read_bytes()
    image_mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return {
        "defect_image_name": path.name,
        "defect_image_mime": image_mime,
        "defect_image_base64": base64.b64encode(image_bytes).decode("ascii"),
    }


def save_defect_sample(conn, event, reported, locked):
    conn.execute(
        """
        insert into defect_samples (
            device_code,
            defect_name,
            image_path,
            defects_json,
            reported,
            locked,
            created_at
        )
        values (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            config["device_code"],
            event.get("defect_name") or "",
            event.get("image_path") or "",
            json.dumps(event.get("defects") or [], ensure_ascii=False),
            int(reported),
            int(locked),
            now_text(),
        ),
    )


def mark_latest_defect_sample_reported(conn, defect_name):
    conn.execute(
        """
        update defect_samples
        set reported = 1
        where id = (
            select id
            from defect_samples
            where device_code = ?
              and defect_name = ?
              and reported = 0
              and locked = 0
            order by id desc
            limit 1
        )
        """,
        (config["device_code"], defect_name),
    )


def get_latest_defect_sample(conn):
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        """
        select defect_name, image_path
        from defect_samples
        where device_code = ?
        order by id desc
        limit 1
        """,
        (config["device_code"],),
    ).fetchone()
    return dict(row) if row else None


def get_local_state(conn):
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        """
        select
            device_code,
            status,
            current_defect,
            defect_locked,
            locked_at,
            last_seen_at,
            pending_command,
            updated_at
        from local_device_state
        where device_code = ?
        """,
        (config["device_code"],),
    ).fetchone()

    state = dict(row)
    state["defect_locked"] = bool(state["defect_locked"])
    return state


def set_running(conn):
    conn.execute(
        """
        update local_device_state
        set
            status = ?,
            current_defect = null,
            defect_locked = 0,
            locked_at = null,
            last_seen_at = null,
            updated_at = ?
        where device_code = ?
        """,
        ("running", now_text(), config["device_code"]),
    )


def set_defect(conn, defect_name, defect_at):
    conn.execute(
        """
        update local_device_state
        set
            status = ?,
            current_defect = ?,
            defect_locked = 1,
            locked_at = ?,
            last_seen_at = ?,
            updated_at = ?
        where device_code = ?
        """,
        (
            "defect",
            defect_name,
            defect_at,
            defect_at,
            defect_at,
            config["device_code"],
        ),
    )


def update_locked_defect(conn):
    conn.execute(
        """
        update local_device_state
        set
            last_seen_at = ?,
            updated_at = ?
        where device_code = ?
        """,
        (
            now_text(),
            now_text(),
            config["device_code"],
        ),
    )


def set_stopped(conn):
    conn.execute(
        """
        update local_device_state
        set
            status = ?,
            updated_at = ?
        where device_code = ?
        """,
        ("stopped", now_text(), config["device_code"]),
    )


def set_pending_command(conn, command):
    conn.execute(
        """
        update local_device_state
        set
            pending_command = ?,
            updated_at = ?
        where device_code = ?
        """,
        (command, now_text(), config["device_code"]),
    )


def clear_pending_command(conn):
    conn.execute(
        """
        update local_device_state
        set
            pending_command = null,
            updated_at = ?
        where device_code = ?
        """,
        (now_text(), config["device_code"]),
    )


def fetch_server_command():
    url = f"{config['server_url']}/api/devices/{config['device_code']}/command"
    data = request_json("GET", url, use_device_token=True)
    return data["command"]


def handle_server_command(command):
    if command == "none":
        return

    with open_database() as conn:
        set_pending_command(conn, command)
        if command == "stop":
            set_stopped(conn)
            notify_main_process("停机")
        elif command == "clear_alarm":
            set_running(conn)
            notify_main_process("复机")
        elif command == "resume":
            set_running(conn)
            notify_main_process("复机")


def notify_main_process(event):
    if command_event_queue is not None:
        command_event_queue.put(event)


def confirm_server_command(command):
    if command == "none":
        return

    url = f"{config['server_url']}/api/devices/{config['device_code']}/command-result"
    request_json(
        "POST",
        url,
        {
            "command": command,
            "result": "done",
        },
        use_device_token=True,
    )


def clear_local_command(command):
    if command == "none":
        return

    with open_database() as conn:
        clear_pending_command(conn)


def report_to_server(payload):
    url = f"{config['server_url']}/api/device-reports"
    return request_json("POST", url, payload, use_device_token=True)


def safe_report_to_server(payload):
    try:
        return report_to_server(payload)
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise HTTPException(
            status_code=502,
            detail=f"主服务器上报失败: HTTP {exc.code} {body}",
        ) from exc
    except (error.URLError, TimeoutError, ConnectionError, RuntimeError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"主服务器连接失败: {exc}",
        ) from exc


def is_server_report_ok(result):
    return result.get("ok", True)


def request_json(method, url, payload=None, use_device_token=False, timeout=20):
    for attempt in range(2):
        body = None
        headers = {}
        if payload is not None:
            body = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
        if use_device_token:
            rejected_token = config["device_token"]
            headers["X-Device-Code"] = config["device_code"]
            headers["X-Device-Token"] = rejected_token

        req = request.Request(url, data=body, headers=headers, method=method)
        try:
            with request.urlopen(req, timeout=timeout) as response:
                return json.loads(response.read().decode())
        except error.HTTPError as exc:
            auth_failed = use_device_token and exc.code in (401, 403)
            if not auth_failed or attempt == 1:
                raise
            logger.warning("设备身份已失效，正在自动重新登记")
            refresh_device_identity(rejected_token)

    raise RuntimeError("设备请求重试失败")


def now_text():
    # 带时区的 ISO 时间可以直接传给总服务端，不会被误认为 UTC。
    return datetime.now().astimezone().isoformat(timespec="seconds")


def database_path():
    return path_from_config(config["database"])


def identity_path():
    return path_from_config(config["identity"])


def path_from_config(value):
    path = Path(value)
    if path.is_absolute():
        return path
    return config_path.parent / path


def start_local_server_in_background(
    config_file=CONFIG_PATH, event_queue=None, startup_timeout=10
):
    """在后台线程启动本地 FastAPI 服务，并等待服务可以访问。

    ``event_queue`` 用于把总服务器的停机、复机命令交回 ``main.py``。同一进程
    中服务已经运行时直接返回原线程；超过 ``startup_timeout`` 仍未启动则抛出
    ``RuntimeError``，避免主程序在本地服务不可用时继续运行。
    """
    global command_event_queue, server_thread
    if server_thread and server_thread.is_alive():
        command_event_queue = event_queue
        return server_thread

    local_config = json.loads(Path(config_file).read_text(encoding="utf-8"))
    port = local_config["port"]
    if port_is_in_use(port):
        raise RuntimeError(
            f"本地端口 {port} 已被其它进程占用。生产环境只启动 main.py，"
            "不要同时独立启动 rdk_server.server"
        )

    command_event_queue = event_queue
    server_thread = threading.Thread(
        target=run_server,
        kwargs={"config_file": config_file},
        daemon=True,
        name="local-device-server",
    )
    server_thread.start()
    logger.info("本地端服务后台启动中: %s", config_file)
    wait_for_server_ready(port, startup_timeout, server_thread)
    return server_thread


def port_is_in_use(port):
    with socket.socket() as client:
        client.settimeout(0.5)
        return client.connect_ex(("127.0.0.1", port)) == 0


def wait_for_server_ready(port, timeout, thread=None):
    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{port}/api/local/status"
    last_error = None

    while time.time() < deadline:
        if thread is not None and not thread.is_alive():
            raise RuntimeError(f"本地端服务启动失败: {url}")
        try:
            with request.urlopen(url, timeout=0.5):
                logger.info("本地端服务已上线: %s", url)
                return
        except (error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = exc
            time.sleep(0.2)

    raise RuntimeError(f"本地端服务启动超时: {url}") from last_error


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG_PATH))
    return parser.parse_args()


def run_server(config_file=None):
    global config_path
    if config_file is None:
        args = parse_args()
        config_file = args.config

    config_path = Path(config_file).resolve()
    load_config()
    uvicorn.run(
        app,
        host=config["host"],
        port=config["port"],
    )


if __name__ == "__main__":
    run_server()
