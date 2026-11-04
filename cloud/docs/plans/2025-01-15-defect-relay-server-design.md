# 瑕疵中转服务器设计文档

**日期：** 2025-01-15
**版本：** 1.0

## 概述

本服务器作为摄像头检测系统与七寸屏显示系统之间的中转枢纽，接收摄像头上报的瑕疵信息，并通过 WebSocket 实时推送给对应的七寸屏设备。

### 技术栈
- **框架：** Python + FastAPI
- **WebSocket：** websockets
- **图像存储：** 本地文件系统
- **服务器：** uvicorn

---

## 整体架构

### 核心组件

| 组件 | 说明 |
|------|------|
| HTTP 服务器 | 监听 `/api/defect` 接口，接收摄像头的瑕疵上报 |
| WebSocket 服务器 | 维护与七寸屏的长连接，管理设备在线状态 |
| 设备连接管理器 | 以 `deviceID` 为 key，存储 WebSocket 连接映射 |
| 离线消息队列 | 每个设备维护一个固定大小的消息队列（10 条） |
| 图像存储服务 | 将 base64 图像解码后保存到本地 `images/` 目录 |
| 日志服务 | 记录所有瑕疵事件到 `logs/defects.log` |
| 鉴权中间件 | 验证请求头中的 `X-API-Token` |

### 工作流程

```
摄像头 --HTTP /api/defect--> 服务器 --WebSocket--> 七寸屏
         (deviceID)              (根据deviceID路由)
```

### 目录结构

```
server/
├── main.py              # 应用入口
├── config.py            # 配置文件
├── requirements.txt     # 依赖
├── api/
│   └── defect.py        # /api/defect 接口
├── websocket/
│   ├── display.py       # WebSocket 连接处理
│   └── manager.py       # 设备连接管理器
├── services/
│   ├── image.py         # 图像存储服务
│   ├── queue.py         # 离线消息队列
│   └── logger.py        # 日志服务
├── middleware/
│   └── auth.py          # 鉴权中间件
├── images/              # 图像文件存储
└── logs/                # 日志文件
```

---

## HTTP 接口

### POST /api/defect - 瑕疵上报

由摄像头调用，上报检测到的瑕疵信息。

**请求头：**
```
Content-Type: application/json
X-API-Token: <摄像头令牌>
```

**请求体：**
```json
{
  "deviceID": "DISPLAY_001",
  "imageBase64": "iVBORw0KGgoAAAANSUhEUg...",
  "defectName": "划痕",
  "timestamp": "2025-01-15T10:30:00Z",
  "severity": "high"
}
```

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| deviceID | string | 是 | 目标七寸屏设备ID |
| imageBase64 | string | 是 | 图像的 base64 编码 |
| defectName | string | 是 | 瑕疵名称 |
| timestamp | string | 否 | 时间戳（ISO 8601） |
| severity | string | 否 | 严重程度 |

**响应（成功）：**
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "imageUrl": "http://server:8000/images/DISPLAY_001_20250115103000.jpg",
    "queued": false
  }
}
```

**响应（目标离线）：**
```json
{
  "code": 0,
  "message": "queued",
  "data": {
    "imageUrl": "http://server:8000/images/DISPLAY_001_20250115103000.jpg",
    "queued": true
  }
}
```

### GET /api/defects/history - 历史记录查询

**请求参数：**
| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| deviceID | string | 否 | 筛选设备ID |
| startTime | string | 否 | 开始时间 |
| endTime | string | 否 | 结束时间 |
| page | int | 否 | 页码，默认 1 |
| pageSize | int | 否 | 每页条数，默认 20 |

**响应：**
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "total": 100,
    "page": 1,
    "pageSize": 20,
    "records": [
      {
        "deviceID": "DISPLAY_001",
        "defectName": "划痕",
        "severity": "high",
        "imageUrl": "http://server:8000/images/...",
        "timestamp": "2025-01-15T10:30:00Z"
      }
    ]
  }
}
```

---

## WebSocket 接口

### 连接地址
```
ws://server:8000/ws/display?token=<设备令牌>
```

### 七寸屏 → 服务器

**心跳消息（每 30 秒）：**
```json
{
  "deviceID": "DISPLAY_001",
  "type": "start",
  "timestamp": "2025-01-15T10:30:00Z"
}
```

| 字段 | 说明 |
|------|------|
| deviceID | 设备唯一标识 |
| type | `"start"` (运行中) 或 `"stop"` (停止) |
| timestamp | 时间戳 |

服务器收到心跳后原样回复。

### 服务器 → 七寸屏

**瑕疵通知：**
```json
{
  "type": "defect",
  "data": {
    "imageUrl": "http://server:8000/images/DISPLAY_001_20250115103000.jpg",
    "defectName": "划痕",
    "timestamp": "2025-01-15T10:30:00Z",
    "severity": "high"
  }
}
```

### 连接管理

| 事件 | 处理逻辑 |
|------|----------|
| 设备连接 | 验证 token，建立 `{deviceID: WebSocket}` 映射 |
| 收到心跳 | 回复原文，更新最后活跃时间 |
| 收到瑕疵 | 查找对应 WebSocket，推送消息 |
| 设备断开 | 从映射中移除，保留离线队列 |
| 设备重连 | 先推送离线队列消息，再处理新消息 |
| 90秒无心跳 | 主动断开连接 |

---

## 数据结构

### 离线消息队列
```python
{
    "DISPLAY_001": [
        {"imageUrl": "...", "defectName": "划痕", "timestamp": "..."},
        {"imageUrl": "...", "defectName": "污渍", "timestamp": "..."},
        # 最多 10 条
    ]
}
```

### 日志格式
```json
{"time": "2025-01-15T10:30:00Z", "deviceID": "DISPLAY_001", "defectName": "划痕", "severity": "high", "imageUrl": "..."}
```

---

## 错误码

| 错误码 | 说明 |
|--------|------|
| 0 | 成功 |
| 1001 | API Token 无效 |
| 1002 | 缺少必填参数 |
| 1003 | 图像 base64 格式错误 |
| 1004 | 目标设备不存在 |
| 1005 | 离线队列已满 |

### WebSocket 关闭码
| 关闭码 | 说明 |
|--------|------|
| 4001 | Token 验证失败 |
| 4002 | 心跳超时 |

---

## 配置

```python
# config.py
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
    IMAGE_DIR = "images"
    LOG_DIR = "logs"
    LOG_FILE = "logs/defects.log"

    # 日志轮转
    LOG_MAX_BYTES = 10 * 1024 * 1024
    LOG_BACKUP_COUNT = 5
```

---

## 依赖

```
fastapi==0.109.0
uvicorn[standard]==0.27.0
websockets==12.0
python-multipart==0.0.6
```

---

## 启动命令

```bash
# 开发环境
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# 生产环境
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```
