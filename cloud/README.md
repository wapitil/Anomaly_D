# 瑕疵中转服务器

摄像头检测瑕疵后，通过此服务器转发给七寸屏显示。支持 WebSocket 实时推送、MySQL 数据持久化、历史记录查询和人工审核功能。

## 功能特性

- **HTTP API**：接收摄像头瑕疵上报
- **WebSocket 推送**：实时推送瑕疵数据到显示设备
- **离线队列**：设备离线时自动缓存消息
- **MySQL 存储**：持久化瑕疵记录
- **历史查询**：支持按设备、时间范围、审核状态查询
- **数据统计**：按时间/设备/类型/严重程度统计
- **人工审核**：支持对瑕疵记录进行人工审核

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置

复制配置文件并修改配置：

```bash
cp config.example.py config.py
```

主要配置项：

```python
# 服务配置
HOST = "0.0.0.0"          # 监听地址
PORT = 8765               # 监听端口

# Token 认证
CAMERA_TOKENS = ["camera_token_123"]   # 摄像头 Token
DISPLAY_TOKENS = ["display_token_001"] # 显示设备 Token

# MySQL 数据库
MYSQL_HOST = "localhost"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = "123456"
MYSQL_DATABASE = "defect_db"

# 队列配置
QUEUE_SIZE = 10            # 离线队列大小
HEARTBEAT_TIMEOUT = 90     # 心跳超时时间（秒）
```

### 启动服务

```bash
python main.py
```

服务启动后：
- API 文档：http://localhost:8765/docs
- 历史记录页面：http://localhost:8765/static/history.html

## API 文档

### 瑕疵上报

**POST** `/api/defect`

请求头需携带摄像头 Token：
```
Authorization: Bearer camera_token_123
```

请求体：
```json
{
  "deviceID": "camera_001",
  "imageBase64": "data:image/jpeg;base64,/9j/4AAQ...",
  "defectName": "划痕",
  "timestamp": "2026-01-28T14:30:00Z",
  "severity": "high"
}
```

响应：
```json
{
  "code": 0,
  "message": "success",
  "data": {
    "imageUrl": "http://localhost:8765/images/camera_001/20260128_143000.jpg",
    "queued": false
  }
}
```

### 历史记录查询

**GET** `/api/defects/history`

参数：
- `deviceID` (可选): 设备ID
- `startTime` (可选): 开始时间 (格式: 2026-01-01 00:00:00)
- `endTime` (可选): 结束时间
- `isDefect` (可选): 审核状态 (1-是异常, 0-不是异常, 不传则全部)
- `page`: 页码，默认 1
- `pageSize`: 每页数量，默认 20

### 统计数据

**GET** `/api/defects/statistics`

参数：
- `deviceID` (可选): 设备ID
- `startTime` (可选): 开始时间
- `endTime` (可选): 结束时间
- `groupBy`: 分组方式
  - `hour`: 按小时统计
  - `day`: 按天统计
  - `device`: 按设备统计
  - `defect`: 按异常类型统计
  - `severity`: 按严重程度统计

### 人工审核

**GET** `/api/review/pending?limit=50`
获取待审核记录列表

**GET** `/api/review/record/{record_id}`
获取单条记录详情

**POST** `/api/review/submit/{record_id}`
提交审核结果：
```json
{
  "isDefect": 1,
  "defectCategory": "表面缺陷",
  "reviewer": "张三",
  "remark": "确认是划痕"
}
```

### WebSocket 连接

**WebSocket** `/ws/display?token=display_token_001`

连接后需定期发送心跳（每 30 秒至少一次）：
```json
{"type": "heartbeat"}
```

接收瑕疵推送：
```json
{
  "type": "defect",
  "data": {
    "imageUrl": "http://localhost:8765/images/...",
    "defectName": "划痕",
    "timestamp": "2026-01-28T14:30:00Z",
    "severity": "high"
  }
}
```

## 目录结构

```
.
├── api/                    # HTTP 接口
│   └── defect.py          # 瑕疵上报、查询、审核 API
├── websocket/              # WebSocket 服务
│   ├── manager.py         # 连接管理器
│   └── display.py         # 显示设备 WebSocket 处理
├── services/               # 业务服务
│   ├── image.py           # 图像存储服务
│   ├── queue.py           # 离线队列
│   ├── logger.py          # 日志服务
│   └── database.py        # MySQL 数据库服务
├── middleware/             # 中间件
│   └── auth.py            # Token 鉴权
├── tests/                  # 测试
│   ├── test_image.py
│   ├── test_queue.py
│   ├── test_logger.py
│   ├── test_auth.py
│   ├── test_defect_api.py
│   ├── test_history_api.py
│   └── test_integration.py
├── scripts/                # 脚本
│   ├── mock_camera.py     # 模拟摄像头
│   └── mock_display.py    # 模拟显示设备
├── static/                 # 静态文件
│   └── history.html       # 历史记录页面
├── images/                 # 图像存储目录
├── logs/                   # 日志文件目录
├── config.py              # 配置文件
├── config.example.py      # 配置文件示例
├── main.py                # 主程序入口
└── requirements.txt       # 依赖列表
```

## 数据库表结构

**defect_records** 表：

| 字段 | 类型 | 说明 |
|------|------|------|
| id | BIGINT | 主键 |
| device_id | VARCHAR(100) | 设备ID |
| defect_name | VARCHAR(200) | 瑕疵名称 |
| severity | VARCHAR(50) | 严重程度 |
| image_url | VARCHAR(500) | 图片URL |
| timestamp | DATETIME | 时间戳 |
| is_defect | TINYINT(1) | 审核状态：NULL-未审核，1-是异常，0-不是异常 |
| defect_category | VARCHAR(200) | 人工审核的异常类别 |
| reviewer | VARCHAR(100) | 审核人 |
| review_time | DATETIME | 审核时间 |
| remark | TEXT | 备注 |

## 测试

运行单元测试：
```bash
pytest tests/
```

运行集成测试：
```bash
pytest tests/test_integration.py
```

## 模拟客户端

模拟摄像头上报：
```bash
python scripts/mock_camera.py
```

模拟显示设备连接：
```bash
python scripts/mock_display.py
```
