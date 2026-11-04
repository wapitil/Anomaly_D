# 瑕疵中转服务器实现计划

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**目标：** 构建 FastAPI 服务器，接收摄像头瑕疵上报并通过 WebSocket 实时推送给七寸屏

**架构：** FastAPI 同时提供 HTTP REST 接口和 WebSocket 服务，设备连接管理器维护 WebSocket 映射，离线消息队列缓存离线设备消息

**技术栈：** Python 3.11+, FastAPI, uvicorn, websockets

---

## Task 1: 项目基础结构

**Files:**
- Create: `requirements.txt`
- Create: `config.py`
- Create: `main.py`
- Create: `api/__init__.py`
- Create: `api/defect.py`
- Create: `websocket/__init__.py`
- Create: `websocket/display.py`
- Create: `websocket/manager.py`
- Create: `services/__init__.py`
- Create: `services/image.py`
- Create: `services/queue.py`
- Create: `services/logger.py`
- Create: `middleware/__init__.py`
- Create: `middleware/auth.py`

**Step 1: 创建 requirements.txt**

```txt
fastapi==0.109.0
uvicorn[standard]==0.27.0
websockets==12.0
python-multipart==0.0.6
pytest==7.4.3
pytest-asyncio==0.21.1
httpx==0.26.0
```

**Step 2: 创建目录结构**

Run:
```bash
mkdir -p api websocket services middleware images logs tests
```

Expected: 目录创建成功

**Step 3: 创建 config.py**

```python
# config.py
from pathlib import Path

class Config:
    # 服务器
    HOST = "0.0.0.0"
    PORT = 8000

    # API Tokens
    CAMERA_TOKENS = ["camera_token_123", "camera_token_456"]
    DISPLAY_TOKENS = ["display_token_001", "display_token_002"]

    # 离线队列
    QUEUE_SIZE = 10

    # 心跳超时（秒）
    HEARTBEAT_TIMEOUT = 90

    # 存储路径
    BASE_DIR = Path(__file__).parent
    IMAGE_DIR = BASE_DIR / "images"
    LOG_DIR = BASE_DIR / "logs"
    LOG_FILE = LOG_DIR / "defects.log"

    # 日志轮转
    LOG_MAX_BYTES = 10 * 1024 * 1024
    LOG_BACKUP_COUNT = 5

    @classmethod
    def init_dirs(cls):
        cls.IMAGE_DIR.mkdir(exist_ok=True)
        cls.LOG_DIR.mkdir(exist_ok=True)
```

**Step 4: 创建 main.py (基础框架)**

```python
# main.py
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from config import Config

Config.init_dirs()

app = FastAPI(title="Defect Relay Server")

# 静态文件服务
app.mount("/images", StaticFiles(directory=str(Config.IMAGE_DIR)), name="images")

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=Config.HOST, port=Config.PORT)
```

**Step 5: 创建空的 __init__.py 文件**

Run:
```bash
touch api/__init__.py websocket/__init__.py services/__init__.py middleware/__init__.py
```

**Step 6: 创建占位文件（后续实现）**

```python
# api/defect.py
from fastapi import APIRouter

router = APIRouter(prefix="/api", tags=["defect"])

@router.post("/defect")
async def report_defect():
    return {"code": 0, "message": "pending"}
```

```python
# websocket/display.py
from fastapi import WebSocket

async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    await websocket.close()
```

```python
# websocket/manager.py
class ConnectionManager:
    pass
```

```python
# services/image.py
pass

# services/queue.py
pass

# services/logger.py
pass

# middleware/auth.py
pass
```

**Step 7: 测试基础启动**

Run:
```bash
python main.py
```

Expected: 服务器启动，访问 http://localhost:8000/health 返回 `{"status": "ok"}`

**Step 8: 提交**

```bash
git add .
git commit -m "feat: add project structure and basic FastAPI setup"
```

---

## Task 2: 日志服务

**Files:**
- Create: `services/logger.py`
- Test: `tests/test_logger.py`

**Step 1: 创建 tests/test_logger.py（先写测试）**

```python
# tests/test_logger.py
import pytest
import json
from pathlib import Path
from services.logger import DefectLogger
from config import Config

@pytest.fixture(autouse=True)
def cleanup_log():
    yield
    if Config.LOG_FILE.exists():
        Config.LOG_FILE.unlink()

def test_log_defect():
    logger = DefectLogger()
    logger.log_defect("DISPLAY_001", "划痕", "high", "http://example.com/img.jpg")

    assert Config.LOG_FILE.exists()
    content = Config.LOG_FILE.read_text(encoding="utf-8")
    log_entry = json.loads(content.strip())

    assert log_entry["deviceID"] == "DISPLAY_001"
    assert log_entry["defectName"] == "划痕"
    assert log_entry["severity"] == "high"
```

**Step 2: 运行测试验证失败**

Run:
```bash
pytest tests/test_logger.py -v
```

Expected: FAIL with "ModuleNotFoundError: No module named 'services.logger'"

**Step 3: 实现 services/logger.py**

```python
# services/logger.py
import json
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
from config import Config

class DefectLogger:
    def __init__(self):
        self.logger = logging.getLogger("defect")
        self.logger.setLevel(logging.INFO)

        # 避免重复添加 handler
        if not self.logger.handlers:
            handler = RotatingFileHandler(
                Config.LOG_FILE,
                maxBytes=Config.LOG_MAX_BYTES,
                backupCount=Config.LOG_BACKUP_COUNT,
                encoding="utf-8"
            )
            handler.setFormatter(logging.Formatter('%(message)s'))
            self.logger.addHandler(handler)

    def log_defect(self, device_id: str, defect_name: str, severity: str, image_url: str):
        entry = {
            "time": datetime.utcnow().isoformat() + "Z",
            "deviceID": device_id,
            "defectName": defect_name,
            "severity": severity,
            "imageUrl": image_url
        }
        self.logger.info(json.dumps(entry, ensure_ascii=False))

# 单例
_logger_instance = None

def get_logger():
    global _logger_instance
    if _logger_instance is None:
        _logger_instance = DefectLogger()
    return _logger_instance
```

**Step 4: 运行测试验证通过**

Run:
```bash
pytest tests/test_logger.py -v
```

Expected: PASS

**Step 5: 提交**

```bash
git add services/logger.py tests/test_logger.py
git commit -m "feat: add defect logging service"
```

---

## Task 3: 图像存储服务

**Files:**
- Create: `services/image.py`
- Test: `tests/test_image.py`

**Step 1: 创建 tests/test_image.py（先写测试）**

```python
# tests/test_image.py
import pytest
import base64
from pathlib import Path
from services.image import ImageService
from config import Config

# 1x1 红色 PNG 的 base64
TEST_IMAGE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="

@pytest.fixture(autouse=True)
def cleanup_images():
    yield
    for f in Config.IMAGE_DIR.glob("*.jpg"):
        f.unlink()

def test_save_image():
    service = ImageService()
    url = service.save_base64_image("DISPLAY_001", TEST_IMAGE_BASE64)

    assert url.startswith("http://")
    assert "/images/" in url
    assert "DISPLAY_001" in url

    # 验证文件存在
    filename = url.split("/")[-1]
    filepath = Config.IMAGE_DIR / filename
    assert filepath.exists()
```

**Step 2: 运行测试验证失败**

Run:
```bash
pytest tests/test_image.py -v
```

Expected: FAIL with "ModuleNotFoundError"

**Step 3: 实现 services/image.py**

```python
# services/image.py
import base64
from pathlib import Path
from datetime import datetime
from config import Config

class ImageService:
    def __init__(self):
        self.base_url = f"http://{Config.HOST}:{Config.PORT}"

    def save_base64_image(self, device_id: str, image_base64: str) -> str:
        """保存 base64 图像并返回 URL"""
        try:
            # 解码 base64
            image_data = base64.b64decode(image_base64)

            # 生成文件名: deviceID_timestamp.jpg
            timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
            filename = f"{device_id}_{timestamp}.jpg"
            filepath = Config.IMAGE_DIR / filename

            # 保存文件
            filepath.write_bytes(image_data)

            return f"{self.base_url}/images/{filename}"
        except Exception as e:
            raise ValueError(f"Invalid base64 image: {str(e)}")

# 单例
_image_service_instance = None

def get_image_service():
    global _image_service_instance
    if _image_service_instance is None:
        _image_service_instance = ImageService()
    return _image_service_instance
```

**Step 4: 运行测试验证通过**

Run:
```bash
pytest tests/test_image.py -v
```

Expected: PASS

**Step 5: 提交**

```bash
git add services/image.py tests/test_image.py
git commit -m "feat: add image storage service"
```

---

## Task 4: 离线消息队列

**Files:**
- Create: `services/queue.py`
- Test: `tests/test_queue.py`

**Step 1: 创建 tests/test_queue.py（先写测试）**

```python
# tests/test_queue.py
import pytest
from services.queue import OfflineQueue

def test_add_and_get_messages():
    queue = OfflineQueue(max_size=3)

    queue.add("DISPLAY_001", {"defect": "A"})
    queue.add("DISPLAY_001", {"defect": "B"})
    queue.add("DISPLAY_001", {"defect": "C"})

    messages = queue.get_and_clear("DISPLAY_001")
    assert len(messages) == 3
    assert messages[0]["defect"] == "A"

    # 再次获取应为空
    messages = queue.get_and_clear("DISPLAY_001")
    assert len(messages) == 0

def test_queue_max_size():
    queue = OfflineQueue(max_size=2)

    queue.add("DISPLAY_001", {"defect": "A"})
    queue.add("DISPLAY_001", {"defect": "B"})
    queue.add("DISPLAY_001", {"defect": "C"})  # 超出，A 应被移除

    messages = queue.get_and_clear("DISPLAY_001")
    assert len(messages) == 2
    assert messages[0]["defect"] == "B"
    assert messages[1]["defect"] == "C"
```

**Step 2: 运行测试验证失败**

Run:
```bash
pytest tests/test_queue.py -v
```

Expected: FAIL with "ModuleNotFoundError"

**Step 3: 实现 services/queue.py**

```python
# services/queue.py
from collections import deque, defaultdict
from typing import Dict, List, Any
from config import Config

class OfflineQueue:
    def __init__(self, max_size: int = None):
        self.max_size = max_size or Config.QUEUE_SIZE
        self._queues: Dict[str, deque] = defaultdict(lambda: deque(maxlen=self.max_size))

    def add(self, device_id: str, message: dict) -> bool:
        """添加消息到队列"""
        self._queues[device_id].append(message)
        return True

    def get_and_clear(self, device_id: str) -> List[dict]:
        """获取并清空队列"""
        messages = list(self._queues[device_id])
        self._queues[device_id].clear()
        return messages

    def has_pending(self, device_id: str) -> bool:
        """检查是否有待处理消息"""
        return len(self._queues[device_id]) > 0

# 单例
_queue_instance = None

def get_queue():
    global _queue_instance
    if _queue_instance is None:
        _queue_instance = OfflineQueue()
    return _queue_instance
```

**Step 4: 运行测试验证通过**

Run:
```bash
pytest tests/test_queue.py -v
```

Expected: PASS

**Step 5: 提交**

```bash
git add services/queue.py tests/test_queue.py
git commit -m "feat: add offline message queue"
```

---

## Task 5: 鉴权中间件

**Files:**
- Modify: `middleware/auth.py`
- Test: `tests/test_auth.py`

**Step 1: 创建 tests/test_auth.py（先写测试）**

```python
# tests/test_auth.py
import pytest
from fastapi import Request, HTTPException
from middleware.auth import validate_camera_token, validate_display_token

def test_valid_camera_token():
    # 模拟请求对象
    class MockRequest:
        def __init__(self, token):
            self.headers = {"x-api-token": token}

    request = MockRequest("camera_token_123")
    result = validate_camera_token(request)
    assert result is True

def test_invalid_camera_token():
    class MockRequest:
        def __init__(self, token):
            self.headers = {"x-api-token": token}

    request = MockRequest("invalid_token")
    with pytest.raises(HTTPException) as exc:
        validate_camera_token(request)
    assert exc.value.status_code == 401
```

**Step 2: 运行测试验证失败**

Run:
```bash
pytest tests/test_auth.py -v
```

Expected: FAIL with "ModuleNotFoundError"

**Step 3: 实现 middleware/auth.py**

```python
# middleware/auth.py
from fastapi import Request, HTTPException
from config import Config

def validate_camera_token(request: Request) -> bool:
    """验证摄像头 Token"""
    token = request.headers.get("x-api-token")
    if token not in Config.CAMERA_TOKENS:
        raise HTTPException(status_code=401, detail="Invalid camera token")
    return True

def validate_display_token(token: str) -> bool:
    """验证七寸屏 Token（用于 WebSocket）"""
    if token not in Config.DISPLAY_TOKENS:
        raise HTTPException(status_code=401, detail="Invalid display token")
    return True
```

**Step 4: 运行测试验证通过**

Run:
```bash
pytest tests/test_auth.py -v
```

Expected: PASS

**Step 5: 提交**

```bash
git add middleware/auth.py tests/test_auth.py
git commit -m "feat: add authentication middleware"
```

---

## Task 6: WebSocket 连接管理器

**Files:**
- Modify: `websocket/manager.py`
- Test: `tests/test_manager.py`

**Step 1: 创建 tests/test_manager.py（先写测试）**

```python
# tests/test_manager.py
import pytest
from websocket.manager import ConnectionManager

def test_register_and_get_connection():
    manager = ConnectionManager()

    # 模拟 WebSocket
    class MockWebSocket:
        pass

    ws = MockWebSocket()
    manager.register("DISPLAY_001", ws)

    assert manager.get_connection("DISPLAY_001") is ws
    assert manager.is_connected("DISPLAY_001") is True

def test_remove_connection():
    manager = ConnectionManager()

    class MockWebSocket:
        pass

    ws = MockWebSocket()
    manager.register("DISPLAY_001", ws)
    manager.remove("DISPLAY_001")

    assert manager.get_connection("DISPLAY_001") is None
    assert manager.is_connected("DISPLAY_001") is False
```

**Step 2: 运行测试验证失败**

Run:
```bash
pytest tests/test_manager.py -v
```

Expected: FAIL

**Step 3: 实现 websocket/manager.py**

```python
# websocket/manager.py
from typing import Dict, Optional
from fastapi import WebSocket
import asyncio

class ConnectionManager:
    def __init__(self):
        self._connections: Dict[str, WebSocket] = {}
        self._last_heartbeat: Dict[str, float] = {}

    def register(self, device_id: str, websocket: WebSocket):
        """注册设备连接"""
        self._connections[device_id] = websocket
        self._last_heartbeat[device_id] = asyncio.get_event_loop().time()

    def remove(self, device_id: str):
        """移除设备连接"""
        self._connections.pop(device_id, None)
        self._last_heartbeat.pop(device_id, None)

    def get_connection(self, device_id: str) -> Optional[WebSocket]:
        """获取设备连接"""
        return self._connections.get(device_id)

    def is_connected(self, device_id: str) -> bool:
        """检查设备是否在线"""
        return device_id in self._connections

    def update_heartbeat(self, device_id: str):
        """更新心跳时间"""
        if device_id in self._last_heartbeat:
            self._last_heartbeat[device_id] = asyncio.get_event_loop().time()

    async def send_to_device(self, device_id: str, message: dict) -> bool:
        """发送消息到指定设备"""
        ws = self.get_connection(device_id)
        if ws:
            try:
                await ws.send_json(message)
                return True
            except:
                self.remove(device_id)
        return False

    async def broadcast(self, message: dict):
        """广播消息到所有连接"""
        for device_id in list(self._connections.keys()):
            await self.send_to_device(device_id, message)

# 单例
_manager_instance = None

def get_manager():
    global _manager_instance
    if _manager_instance is None:
        _manager_instance = ConnectionManager()
    return _manager_instance
```

**Step 4: 运行测试验证通过**

Run:
```bash
pytest tests/test_manager.py -v
```

Expected: PASS

**Step 5: 提交**

```bash
git add websocket/manager.py tests/test_manager.py
git commit -m "feat: add WebSocket connection manager"
```

---

## Task 7: WebSocket 端点

**Files:**
- Modify: `websocket/display.py`
- Modify: `main.py`（注册 WebSocket 路由）

**Step 1: 修改 websocket/display.py**

```python
# websocket/display.py
import json
import asyncio
from fastapi import WebSocket, WebSocketDisconnect, Query
from websocket.manager import get_manager
from middleware.auth import validate_display_token
from services.queue import get_queue
from config import Config

manager = get_manager()
queue = get_queue()

@router.websocket("/ws/display")
async def websocket_display(
    websocket: WebSocket,
    token: str = Query(...),
):
    """七寸屏 WebSocket 连接端点"""
    try:
        validate_display_token(token)
    except:
        await websocket.close(code=4001, reason="Invalid token")
        return

    await websocket.accept()

    # 获取设备 ID（从客户端发送的第一个消息获取）
    device_id = None

    try:
        # 等待第一个消息获取 deviceID
        init_data = await websocket.receive_json()
        device_id = init_data.get("deviceID")

        if not device_id:
            await websocket.close(code=4002, reason="Missing deviceID")
            return

        # 注册连接
        manager.register(device_id, websocket)

        # 发送离线队列消息
        if queue.has_pending(device_id):
            pending = queue.get_and_clear(device_id)
            for msg in pending:
                await websocket.send_json({"type": "defect", "data": msg})

        # 回复初始化消息
        await websocket.send_json(init_data)

        # 消息循环
        while True:
            data = await websocket.receive_json()

            # 处理心跳
            if "deviceID" in data and "type" in data:
                device_id = data["deviceID"]
                manager.update_heartbeat(device_id)
                # 回复心跳
                await websocket.send_json(data)

    except WebSocketDisconnect:
        if device_id:
            manager.remove(device_id)
    except Exception as e:
        if device_id:
            manager.remove(device_id)
```

**Step 2: 修改 main.py 注册路由**

```python
# main.py
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from api.defect import router as defect_router
from websocket.display import websocket_display
from config import Config

Config.init_dirs()

app = FastAPI(title="Defect Relay Server")

# 静态文件服务
app.mount("/images", StaticFiles(directory=str(Config.IMAGE_DIR)), name="images")

# 路由
app.include_router(defect_router)

# WebSocket
@app.websocket("/ws/display")
async def ws_display(websocket: WebSocket, token: str):
    await websocket_display(websocket, token)

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=Config.HOST, port=Config.PORT)
```

**Step 3: 提交**

```bash
git add websocket/display.py main.py
git commit -m "feat: add WebSocket endpoint for display devices"
```

---

## Task 8: HTTP 瑕疵上报接口

**Files:**
- Modify: `api/defect.py`
- Test: `tests/test_defect_api.py`

**Step 1: 创建 tests/test_defect_api.py（先写测试）**

```python
# tests/test_defect_api.py
import pytest
from fastapi.testclient import TestClient
from main import app
from config import Config

TEST_IMAGE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="

client = TestClient(app)

def test_report_defect_success():
    headers = {"x-api-token": Config.CAMERA_TOKENS[0]}
    payload = {
        "deviceID": "DISPLAY_001",
        "imageBase64": TEST_IMAGE_BASE64,
        "defectName": "划痕"
    }

    response = client.post("/api/defect", json=payload, headers=headers)

    assert response.status_code == 200
    data = response.json()
    assert data["code"] == 0
    assert "imageUrl" in data["data"]

def test_report_defect_invalid_token():
    headers = {"x-api-token": "invalid_token"}
    payload = {
        "deviceID": "DISPLAY_001",
        "imageBase64": TEST_IMAGE_BASE64,
        "defectName": "划痕"
    }

    response = client.post("/api/defect", json=payload, headers=headers)

    assert response.status_code == 401
```

**Step 2: 运行测试验证失败**

Run:
```bash
pytest tests/test_defect_api.py -v
```

Expected: FAIL (接口未正确实现)

**Step 3: 实现 api/defect.py**

```python
# api/defect.py
from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel
from typing import Optional
from services.image import get_image_service
from services.logger import get_logger
from services.queue import get_queue
from websocket.manager import get_manager
from middleware.auth import validate_camera_token

router = APIRouter(prefix="/api", tags=["defect"])

image_service = get_image_service()
logger = get_logger()
queue = get_queue()
manager = get_manager()

class DefectReport(BaseModel):
    deviceID: str
    imageBase64: str
    defectName: str
    timestamp: Optional[str] = None
    severity: Optional[str] = "medium"

@router.post("/defect")
async def report_defect(report: DefectReport, request: Request):
    """接收摄像头瑕疵上报"""
    # 验证 Token
    validate_camera_token(request)

    # 保存图像
    try:
        image_url = image_service.save_base64_image(report.deviceID, report.imageBase64)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 构造消息
    message = {
        "imageUrl": image_url,
        "defectName": report.defectName,
        "timestamp": report.timestamp,
        "severity": report.severity
    }

    # 记录日志
    logger.log_defect(report.deviceID, report.defectName, report.severity, image_url)

    # 发送到设备
    queued = False
    if manager.is_connected(report.deviceID):
        await manager.send_to_device(report.deviceID, {"type": "defect", "data": message})
    else:
        # 设备离线，加入队列
        queue.add(report.deviceID, message)
        queued = True

    return {
        "code": 0,
        "message": "queued" if queued else "success",
        "data": {
            "imageUrl": image_url,
            "queued": queued
        }
    }
```

**Step 4: 运行测试验证通过**

Run:
```bash
pytest tests/test_defect_api.py -v
```

Expected: PASS

**Step 5: 提交**

```bash
git add api/defect.py tests/test_defect_api.py
git commit -m "feat: add defect report API endpoint"
```

---

## Task 9: 历史记录查询接口

**Files:**
- Modify: `api/defect.py`
- Test: `tests/test_history_api.py`

**Step 1: 创建 tests/test_history_api.py（先写测试）**

```python
# tests/test_history_api.py
import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_get_history():
    response = client.get("/api/defects/history?deviceID=DISPLAY_001&page=1&pageSize=10")

    assert response.status_code == 200
    data = response.json()
    assert data["code"] == 0
    assert "records" in data["data"]
```

**Step 2: 运行测试验证失败**

Run:
```bash
pytest tests/test_history_api.py -v
```

Expected: FAIL

**Step 3: 添加历史查询接口到 api/defect.py**

```python
# 在 api/defect.py 中添加
import json
from pathlib import Path
from config import Config

@router.get("/defects/history")
async def get_history(
    deviceID: Optional[str] = None,
    startTime: Optional[str] = None,
    endTime: Optional[str] = None,
    page: int = 1,
    pageSize: int = 20
):
    """查询历史瑕疵记录"""
    log_file = Config.LOG_FILE

    if not log_file.exists():
        return {
            "code": 0,
            "message": "success",
            "data": {
                "total": 0,
                "page": page,
                "pageSize": pageSize,
                "records": []
            }
        }

    # 读取日志
    records = []
    for line in log_file.read_text(encoding="utf-8").strip().split("\n"):
        if not line:
            continue
        entry = json.loads(line)

        # 过滤
        if deviceID and entry.get("deviceID") != deviceID:
            continue
        if startTime and entry.get("time") < startTime:
            continue
        if endTime and entry.get("time") > endTime:
            continue

        records.append(entry)

    # 分页
    total = len(records)
    start = (page - 1) * pageSize
    end = start + pageSize
    page_records = records[start:end]

    return {
        "code": 0,
        "message": "success",
        "data": {
            "total": total,
            "page": page,
            "pageSize": pageSize,
            "records": page_records
        }
    }
```

**Step 4: 运行测试验证通过**

Run:
```bash
pytest tests/test_history_api.py -v
```

Expected: PASS

**Step 5: 提交**

```bash
git add api/defect.py tests/test_history_api.py
git commit -m "feat: add history query API endpoint"
```

---

## Task 10: 心跳超时清理任务

**Files:**
- Modify: `main.py`

**Step 1: 添加心跳超时检查**

在 `main.py` 中添加：

```python
# main.py 添加
import asyncio
from websocket.manager import get_manager
from config import Config

manager = get_manager()

@app.on_event("startup")
async def startup_event():
    """启动心跳检查任务"""
    asyncio.create_task(heartbeat_checker())

async def heartbeat_checker():
    """定期检查并清理超时连接"""
    while True:
        await asyncio.sleep(30)  # 每 30 秒检查一次
        current_time = asyncio.get_event_loop().time()
        timeout_devices = []

        for device_id, last_time in manager._last_heartbeat.items():
            if current_time - last_time > Config.HEARTBEAT_TIMEOUT:
                timeout_devices.append(device_id)

        for device_id in timeout_devices:
            ws = manager.get_connection(device_id)
            if ws:
                await ws.close(code=4002, reason="Heartbeat timeout")
            manager.remove(device_id)
```

**Step 2: 提交**

```bash
git add main.py
git commit -m "feat: add heartbeat timeout checker"
```

---

## Task 11: 集成测试

**Files:**
- Create: `tests/test_integration.py`

**Step 1: 创建集成测试**

```python
# tests/test_integration.py
import pytest
import asyncio
from fastapi.testclient import TestClient
from main import app
from config import Config

TEST_IMAGE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="

client = TestClient(app)

@pytest.mark.asyncio
async def test_full_flow():
    """测试完整流程：离线 -> 上报 -> 重连 -> 推送"""
    # 1. 设备离线时上报瑕疵
    headers = {"x-api-token": Config.CAMERA_TOKENS[0]}
    payload = {
        "deviceID": "TEST_DISPLAY",
        "imageBase64": TEST_IMAGE_BASE64,
        "defectName": "测试瑕疵"
    }

    response = client.post("/api/defect", json=payload, headers=headers)
    assert response.json()["data"]["queued"] is True

    # 2. 查询历史确认记录
    history = client.get("/api/defects/history?deviceID=TEST_DISPLAY")
    assert history.json()["data"]["total"] > 0
```

**Step 2: 运行集成测试**

Run:
```bash
pytest tests/test_integration.py -v
```

Expected: PASS

**Step 3: 提交**

```bash
git add tests/test_integration.py
git commit -m "test: add integration tests"
```

---

## Task 12: 完善配置与文档

**Files:**
- Create: `README.md`
- Create: `config.example.py`

**Step 1: 创建 README.md**

```markdown
# 瑕疵中转服务器

摄像头检测瑕疵后，通过此服务器转发给七寸屏显示。

## 快速开始

\`\`\`bash
# 安装依赖
pip install -r requirements.txt

# 复制配置文件
cp config.example.py config.py

# 启动服务器
python main.py
\`\`\`

## API 文档

启动后访问 http://localhost:8000/docs 查看 Swagger 文档。

## 目录结构

- `api/` - HTTP 接口
- `websocket/` - WebSocket 服务
- `services/` - 业务服务（图像、队列、日志）
- `middleware/` - 中间件（鉴权）
- `images/` - 图像存储
- `logs/` - 日志文件
\`\`\`

**Step 2: 创建 config.example.py**

```python
# config.example.py
from pathlib import Path

class Config:
    HOST = "0.0.0.0"
    PORT = 8000

    # 修改为实际的 API Tokens
    CAMERA_TOKENS = ["your_camera_token_here"]
    DISPLAY_TOKENS = ["your_display_token_here"]

    QUEUE_SIZE = 10
    HEARTBEAT_TIMEOUT = 90

    BASE_DIR = Path(__file__).parent
    IMAGE_DIR = BASE_DIR / "images"
    LOG_DIR = BASE_DIR / "logs"
    LOG_FILE = LOG_DIR / "defects.log"

    LOG_MAX_BYTES = 10 * 1024 * 1024
    LOG_BACKUP_COUNT = 5

    @classmethod
    def init_dirs(cls):
        cls.IMAGE_DIR.mkdir(exist_ok=True)
        cls.LOG_DIR.mkdir(exist_ok=True)
```

**Step 3: 更新 .gitignore**

确保 `config.py` 在 `.gitignore` 中（已存在）

**Step 4: 提交**

```bash
git add README.md config.example.py
git commit -m "docs: add README and config example"
```

---

## Task 13: 最终验证

**Step 1: 运行所有测试**

```bash
pytest tests/ -v
```

Expected: 所有测试通过

**Step 2: 启动服务器**

```bash
python main.py
```

Expected: 服务器成功启动，监听 8000 端口

**Step 3: 访问健康检查**

浏览器访问: http://localhost:8000/health

Expected: `{"status": "ok"}`

**Step 4: 访问 API 文档**

浏览器访问: http://localhost:8000/docs

Expected: 显示 Swagger API 文档

**Step 5: 提交最终版本**

```bash
git add .
git commit -m "feat: complete defect relay server implementation"
```

---

## 实现完成清单

- [ ] 项目结构创建
- [ ] 日志服务
- [ ] 图像存储服务
- [ ] 离线消息队列
- [ ] 鉴权中间件
- [ ] WebSocket 连接管理器
- [ ] WebSocket 端点
- [ ] HTTP 瑕疵上报接口
- [ ] 历史记录查询接口
- [ ] 心跳超时清理
- [ ] 集成测试
- [ ] 文档完善
