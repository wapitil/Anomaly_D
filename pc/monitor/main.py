import base64
import binascii
import os
import secrets
import shutil
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

import uvicorn
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles

import wechat_demo

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "data" / "app.db"
BACKUP_DIR = BASE_DIR / "data" / "backups"
STATIC_DIR = BASE_DIR / "static"
DEFECT_IMAGE_DIR = BASE_DIR / "data" / "defect_images"

SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8000
RELOAD_SERVER = True

STATUS_RUNNING = "running"
STATUS_DEFECT = "defect"
STATUS_STOPPED = "stopped"
VALID_STATUSES = {STATUS_RUNNING, STATUS_DEFECT, STATUS_STOPPED}

COMMAND_STOP = "stop"
COMMAND_CLEAR_ALARM = "clear_alarm"
COMMAND_RESUME = "resume"

CUSTOMER_USERNAME = os.getenv("CUSTOMER_USERNAME", "admin")
CUSTOMER_PASSWORD = os.getenv("CUSTOMER_PASSWORD", "admin123")
DEVICE_TOKEN_BYTES = 32
WECHAT_TICKET_BYTES = 24


app = FastAPI(title="Customer Device Monitor")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
customer_auth = HTTPBasic(auto_error=False)


@app.on_event("startup")
def start_app():
    restore_latest_database()
    prepare_database()
    backup_database()


@app.get("/")
def show_page(
    request: Request,
    credentials: HTTPBasicCredentials = Depends(customer_auth),
):
    check_customer_or_ticket(request, credentials, allow_closed=True)
    return FileResponse(STATIC_DIR / "detail.html")


@app.get("/wechat/callback")
def verify_wechat_callback(signature: str, timestamp: str, nonce: str, echostr: str):
    content = wechat_demo.verify_callback(signature, timestamp, nonce, echostr)
    return PlainTextResponse(content)


@app.post("/api/wechat-demo-alert")
def send_wechat_demo_alert(credentials: HTTPBasicCredentials = Depends(customer_auth)):
    check_customer(credentials)
    return wechat_demo.send_demo_alert()


@app.post("/api/device-register")
def register_device(device: dict, request: Request):
    """使用 RDK 硬件序列号登记设备。"""
    hardware_serial = device.get("hardware_serial") or device.get("device_id")
    if not hardware_serial:
        raise HTTPException(status_code=400, detail="missing hardware_serial")

    device["device_id"] = hardware_serial
    with open_database() as conn:
        identity = save_registered_device(conn, device, request.client.host)
        set_device_running(conn, identity["device_code"])

    backup_database()
    return {
        "ok": True,
        "hardware_serial": hardware_serial,
        "device_code": identity["device_code"],
        "device_token": identity["device_token"],
    }


@app.post("/api/devices")
def save_running_device(
    device: dict,
    request: Request,
    credentials: HTTPBasicCredentials = Depends(customer_auth),
):
    """客户点击恢复运行后，总服务器先更新展示状态。"""
    ticket = check_customer_or_ticket(request, credentials, device["device_code"])
    with open_database() as conn:
        set_device_running(conn, device["device_code"])
        set_device_command(conn, device["device_code"], COMMAND_RESUME)
        close_wechat_tickets(conn, device["device_code"], ticket)

    return {
        "ok": True,
        "device_code": device["device_code"],
        "status": STATUS_RUNNING,
        "command": COMMAND_RESUME,
    }


@app.post("/api/device-reports")
def receive_device_report(
    report: dict,
    background_tasks: BackgroundTasks,
    x_device_code: str = Header(default=None),
    x_device_token: str = Header(default=None),
):
    """每个本地端把自己的设备状态摘要上报到总服务器。"""
    check_device(x_device_code, x_device_token)
    if report["device_code"] != x_device_code:
        raise HTTPException(status_code=403, detail="device_code mismatch")

    status = report["status"]
    if status not in VALID_STATUSES:
        return {
            "ok": False,
            "error": "invalid status",
            "valid_status": sorted(VALID_STATUSES),
        }

    with open_database() as conn:
        try:
            defect_name = save_device_report(conn, report)
            if defect_name:
                defect_at = get_current_defect_at(conn, report["device_code"])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if defect_name:
        ticket = create_wechat_ticket(
            report["device_code"],
            defect_name,
            defect_at,
        )
        background_tasks.add_task(
            wechat_demo.send_defect_alert,
            report["device_code"],
            defect_name,
            report.get("defect_at"),
            ticket,
        )

    result = {
        "ok": True,
        "device_code": report["device_code"],
        "status": status,
    }
    if defect_name:
        result["defect_name"] = defect_name
    return result


@app.post("/api/devices/{device_code}/stop")
def stop_device(
    device_code: str,
    request: Request,
    credentials: HTTPBasicCredentials = Depends(customer_auth),
):
    """客户点击停机后，记录停机时间。"""
    ticket = check_customer_or_ticket(request, credentials, device_code)
    with open_database() as conn:
        set_device_stopped(conn, device_code)
        set_device_command(conn, device_code, COMMAND_STOP)
        close_wechat_tickets(conn, device_code, ticket)

    return {
        "ok": True,
        "device_code": device_code,
        "status": STATUS_STOPPED,
        "command": COMMAND_STOP,
    }


@app.post("/api/devices/{device_code}/false-alarm")
def mark_false_alarm(
    device_code: str,
    request: Request,
    credentials: HTTPBasicCredentials = Depends(customer_auth),
):
    """客户判断为误报后，清除当前缺陷，并通知本地端解除缺陷锁定。"""
    ticket = check_customer_or_ticket(request, credentials, device_code)
    with open_database() as conn:
        set_device_running(conn, device_code)
        set_device_command(conn, device_code, COMMAND_CLEAR_ALARM)
        close_wechat_tickets(conn, device_code, ticket)

    return {
        "ok": True,
        "device_code": device_code,
        "status": STATUS_RUNNING,
        "command": COMMAND_CLEAR_ALARM,
    }


@app.get("/api/devices/{device_code}/command")
def get_device_command(
    device_code: str,
    x_device_code: str = Header(default=None),
    x_device_token: str = Header(default=None),
):
    """本地端轮询这个接口，读取客户在总服务器上的操作指令。"""
    check_device(x_device_code, x_device_token)
    if device_code != x_device_code:
        raise HTTPException(status_code=403, detail="device_code mismatch")

    with open_database() as conn:
        command = get_pending_command(conn, device_code)

    return {
        "device_code": device_code,
        "command": command,
    }


@app.post("/api/devices/{device_code}/command-result")
def save_command_result(
    device_code: str,
    result: dict,
    x_device_code: str = Header(default=None),
    x_device_token: str = Header(default=None),
):
    """本地端执行完指令后调用，清除总服务器上的待执行指令。"""
    check_device(x_device_code, x_device_token)
    if device_code != x_device_code:
        raise HTTPException(status_code=403, detail="device_code mismatch")

    with open_database() as conn:
        clear_device_command(conn, device_code)

    return {
        "ok": True,
        "device_code": device_code,
        "command": result.get("command"),
        "cleared": True,
    }


@app.get("/api/devices")
def list_devices(
    request: Request,
    credentials: HTTPBasicCredentials = Depends(customer_auth),
):
    ticket = check_customer_or_ticket(request, credentials, allow_closed=True)
    with open_database() as conn:
        conn.row_factory = sqlite3.Row
        where_sql = ""
        params = ()
        if ticket:
            where_sql = "where device_code = ?"
            params = (ticket["device_code"],)
        rows = conn.execute(
            f"""
            select
                device_code,
                status,
                current_defect,
                defect_at,
                defect_image_name,
                defect_image_mime,
                stopped_at,
                pending_command,
                updated_at
            from customer_device_status
            {where_sql}
            order by device_code
            """,
            params,
        ).fetchall()

    return {"items": [device_item(row, request) for row in rows]}


@app.get("/api/devices/{device_code}/defect-image")
def show_defect_image(
    device_code: str,
    request: Request,
    credentials: HTTPBasicCredentials = Depends(customer_auth),
):
    check_customer_or_ticket(request, credentials, device_code, allow_closed=True)
    with open_database() as conn:
        row = conn.execute(
            """
            select defect_image_name, defect_image_mime
            from customer_device_status
            where device_code = ?
            """,
            (device_code,),
        ).fetchone()

    if not row or not row[0]:
        return PlainTextResponse("not found", status_code=404)

    return FileResponse(
        defect_image_path(device_code, row[0]),
        media_type=row[1],
        filename=row[0],
    )


def open_database():
    return sqlite3.connect(DATABASE_PATH)


# app.db 被误删时，从最近一次备份恢复。
def restore_latest_database():
    if DATABASE_PATH.exists() or not BACKUP_DIR.is_dir():
        return

    backups = list(BACKUP_DIR.glob("app_*.db"))
    backups.sort(key=lambda path: path.stat().st_mtime)
    if not backups:
        return

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(backups[-1], DATABASE_PATH)
    print(f"数据库已从备份恢复: {backups[-1]}")


# 使用 SQLite backup API，保留最近 10 份完整备份。
def backup_database():
    if not DATABASE_PATH.is_file():
        return

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_path = BACKUP_DIR / f"app_{timestamp}.db"

    with sqlite3.connect(DATABASE_PATH) as source:
        with sqlite3.connect(backup_path) as destination:
            source.backup(destination)

    backups = list(BACKUP_DIR.glob("app_*.db"))
    backups.sort(key=lambda path: path.stat().st_mtime)
    for old_backup in backups[:-10]:
        old_backup.unlink()


def check_customer(credentials):
    if not credentials:
        raise HTTPException(
            status_code=401,
            detail="missing customer credentials",
            headers={"WWW-Authenticate": "Basic"},
        )

    username_ok = secrets.compare_digest(credentials.username, CUSTOMER_USERNAME)
    password_ok = secrets.compare_digest(credentials.password, CUSTOMER_PASSWORD)
    if not username_ok or not password_ok:
        raise HTTPException(
            status_code=401,
            detail="invalid customer credentials",
            headers={"WWW-Authenticate": "Basic"},
        )


def check_customer_or_ticket(
    request, credentials, device_code=None, allow_closed=False
):
    ticket = check_ticket_from_query(request, device_code, allow_closed)
    if ticket:
        return ticket

    check_customer(credentials)
    return None


def check_ticket_from_query(request, device_code=None, allow_closed=False):
    ticket = request.query_params.get("ticket")
    query_device = request.query_params.get("device")
    if not ticket:
        return None

    with open_database() as conn:
        row = conn.execute(
            """
            select
                t.device_code,
                t.defect_name,
                t.defect_at,
                t.used_at,
                s.status,
                s.current_defect,
                s.defect_at
            from wechat_access_tickets t
            left join customer_device_status s on s.device_code = t.device_code
            where t.ticket = ?
            """,
            (ticket,),
        ).fetchone()

    if not row:
        raise HTTPException(status_code=401, detail="invalid wechat ticket")
    if query_device and query_device != row[0]:
        raise HTTPException(status_code=403, detail="ticket device mismatch")
    if device_code and device_code != row[0]:
        raise HTTPException(status_code=403, detail="ticket device mismatch")
    ticket_closed = (
        row[3] or row[4] != STATUS_DEFECT or row[5] != row[1] or row[6] != row[2]
    )
    if ticket_closed and not allow_closed:
        raise HTTPException(status_code=401, detail="wechat ticket is no longer active")

    return {
        "ticket": ticket,
        "device_code": row[0],
        "closed": bool(ticket_closed),
    }


def check_device(device_code, device_token):
    if not device_code or not device_token:
        raise HTTPException(status_code=401, detail="missing device auth")

    with open_database() as conn:
        row = conn.execute(
            """
            select device_token
            from registered_devices
            where device_code = ?
            """,
            (device_code,),
        ).fetchone()

    if not row or not secrets.compare_digest(row[0], device_token):
        raise HTTPException(status_code=401, detail="invalid device token")


def prepare_database():
    """创建总服务器汇总表。"""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFECT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    with open_database() as conn:
        conn.execute(
            """
            create table if not exists registered_devices (
                device_id text primary key,
                device_code text not null unique,
                device_token text not null,
                hostname text,
                client_host text,
                local_port integer,
                first_seen_at text not null default current_timestamp,
                last_seen_at text not null default current_timestamp
            )
            """
        )
        conn.execute(
            """
            create table if not exists customer_device_status (
                device_code text primary key,
                status text not null,
                current_defect text,
                defect_at text,
                defect_image_name text,
                defect_image_mime text,
                stopped_at text,
                pending_command text,
                created_at text not null default current_timestamp,
                updated_at text not null default current_timestamp
            )
            """
        )
        conn.execute(
            """
            create table if not exists wechat_access_tickets (
                ticket text primary key,
                device_code text not null,
                defect_name text not null,
                defect_at text not null,
                used_at integer,
                created_at integer not null
            )
            """
        )


def save_registered_device(conn, device, client_host):
    row = conn.execute(
        """
        select device_code, device_token
        from registered_devices
        where device_id = ?
        """,
        (device["device_id"],),
    ).fetchone()

    if row:
        conn.execute(
            """
            update registered_devices
            set
                hostname = ?,
                client_host = ?,
                local_port = ?,
                last_seen_at = current_timestamp
            where device_id = ?
            """,
            (
                device.get("hostname"),
                client_host,
                device.get("local_port"),
                device["device_id"],
            ),
        )
        return {
            "device_code": row[0],
            "device_token": row[1],
        }

    device_code = device["device_id"]
    device_token = secrets.token_urlsafe(DEVICE_TOKEN_BYTES)
    conn.execute(
        """
        insert into registered_devices (
            device_id,
            device_code,
            device_token,
            hostname,
            client_host,
            local_port
        )
        values (?, ?, ?, ?, ?, ?)
        """,
        (
            device["device_id"],
            device_code,
            device_token,
            device.get("hostname"),
            client_host,
            device.get("local_port"),
        ),
    )
    return {
        "device_code": device_code,
        "device_token": device_token,
    }


def set_device_running(conn, device_code):
    conn.execute(
        """
        insert into customer_device_status (
            device_code,
            status,
            current_defect,
            defect_at,
            defect_image_name,
            defect_image_mime,
            stopped_at
        )
        values (?, ?, null, null, null, null, null)
        on conflict(device_code) do update set
            status = ?,
            current_defect = null,
            defect_at = null,
            defect_image_name = null,
            defect_image_mime = null,
            stopped_at = null,
            updated_at = current_timestamp
        """,
        (device_code, STATUS_RUNNING, STATUS_RUNNING),
    )


def save_device_report(conn, report):
    status = report["status"]
    if status == STATUS_RUNNING:
        set_device_running(conn, report["device_code"])
        return None

    if status == STATUS_DEFECT:
        defect_name = report["defect_name"]
        image = save_defect_image(report)
        set_device_defect(
            conn,
            report["device_code"],
            defect_name,
            report.get("defect_at"),
            image,
        )
        return defect_name

    set_device_stopped(conn, report["device_code"])
    return None


def set_device_defect(conn, device_code, defect_name, defect_at=None, image=None):
    defect_time = defect_at or current_time(conn)
    image_name = image["name"] if image else None
    image_mime = image["mime"] if image else None
    conn.execute(
        """
        insert into customer_device_status (
            device_code,
            status,
            current_defect,
            defect_at,
            defect_image_name,
            defect_image_mime,
            stopped_at
        )
        values (?, ?, ?, ?, ?, ?, null)
        on conflict(device_code) do update set
            status = ?,
            current_defect = ?,
            defect_at = ?,
            defect_image_name = ?,
            defect_image_mime = ?,
            stopped_at = null,
            updated_at = current_timestamp
        """,
        (
            device_code,
            STATUS_DEFECT,
            defect_name,
            defect_time,
            image_name,
            image_mime,
            STATUS_DEFECT,
            defect_name,
            defect_time,
            image_name,
            image_mime,
        ),
    )


def set_device_stopped(conn, device_code):
    conn.execute(
        """
        insert into customer_device_status (
            device_code,
            status,
            stopped_at
        )
        values (?, ?, current_timestamp)
        on conflict(device_code) do update set
            status = ?,
            stopped_at = current_timestamp,
            updated_at = current_timestamp
        """,
        (device_code, STATUS_STOPPED, STATUS_STOPPED),
    )


def set_device_command(conn, device_code, command):
    conn.execute(
        """
        insert into customer_device_status (
            device_code,
            status,
            pending_command
        )
        values (?, ?, ?)
        on conflict(device_code) do update set
            pending_command = ?,
            updated_at = current_timestamp
        """,
        (device_code, STATUS_RUNNING, command, command),
    )


def get_pending_command(conn, device_code):
    row = conn.execute(
        """
        select pending_command
        from customer_device_status
        where device_code = ?
        """,
        (device_code,),
    ).fetchone()

    if not row or not row[0]:
        return "none"
    return row[0]


def clear_device_command(conn, device_code):
    conn.execute(
        """
        update customer_device_status
        set
            pending_command = null,
            updated_at = current_timestamp
        where device_code = ?
        """,
        (device_code,),
    )


def create_wechat_ticket(device_code, defect_name, defect_at):
    ticket = secrets.token_urlsafe(WECHAT_TICKET_BYTES)
    now = int(time.time())
    with open_database() as conn:
        conn.execute(
            """
            insert into wechat_access_tickets (
                ticket,
                device_code,
                defect_name,
                defect_at,
                created_at
            )
            values (?, ?, ?, ?, ?)
            """,
            (ticket, device_code, defect_name, defect_at, now),
        )
    return ticket


def close_wechat_tickets(conn, device_code, ticket=None):
    now = int(time.time())
    if ticket:
        conn.execute(
            """
            update wechat_access_tickets
            set used_at = ?
            where ticket = ?
            """,
            (now, ticket["ticket"]),
        )
        return

    conn.execute(
        """
        update wechat_access_tickets
        set used_at = ?
        where device_code = ? and used_at is null
        """,
        (now, device_code),
    )


def get_current_defect_at(conn, device_code):
    row = conn.execute(
        """
        select defect_at
        from customer_device_status
        where device_code = ?
        """,
        (device_code,),
    ).fetchone()
    return row[0]


def current_time(conn):
    return conn.execute("select current_timestamp").fetchone()[0]


def save_defect_image(report):
    image_base64 = report.get("defect_image_base64")
    if not image_base64:
        return None

    image_name = Path(report["defect_image_name"]).name
    image_mime = report.get("defect_image_mime") or "application/octet-stream"
    path = defect_image_path(report["device_code"], image_name)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        image_bytes = base64.b64decode(image_base64, validate=True)
    except binascii.Error as exc:
        raise ValueError("invalid defect_image_base64") from exc

    path.write_bytes(image_bytes)
    return {
        "name": image_name,
        "mime": image_mime,
    }


def defect_image_path(device_code, image_name):
    return DEFECT_IMAGE_DIR / device_code / Path(image_name).name


def device_item(row, request=None):
    item = dict(row)
    if item["defect_image_name"]:
        item["defect_image_url"] = image_url(item["device_code"], request)
    return item


def image_url(device_code, request=None):
    query = ""
    if request and request.query_params.get("ticket"):
        query = "?" + urlencode(
            {
                "device": device_code,
                "ticket": request.query_params["ticket"],
            }
        )
    return f"/api/devices/{device_code}/defect-image{query}"


def run_server():
    uvicorn.run("main:app", host=SERVER_HOST, port=SERVER_PORT, reload=RELOAD_SERVER)


if __name__ == "__main__":
    run_server()
