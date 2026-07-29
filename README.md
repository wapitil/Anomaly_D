# Anomaly_D 主服务器

主服务器接收 RDK 上报，保存设备状态和缺陷图片，并提供客户处理页面。

## 设备身份

每台 RDK 使用硬件序列号作为唯一身份，不再生成 `device-0001` 这类编号。

运行流程：

```text
RDK 读取硬件序列号
  -> 向主服务器登记
  -> 主服务器按序列号查询或创建记录
  -> 返回 device_token
  -> RDK 保存 token 并开始上报
```

现有接口继续使用 `device_code` 字段以保持兼容，但它的值就是硬件序列号。

RDK 每次启动都会重新登记：

- 数据库正常时，主服务器复用原设备和原 token。
- `app.db` 被删除并重建时，主服务器按同一序列号重新创建设备并返回新 token。
- RDK 会保存新 token，后续上报可以自动恢复。

## 数据

```text
data/app.db          主数据库
data/backups/        最近 10 份数据库备份
data/defect_images/  缺陷图片
```

主服务器启动时会自动备份数据库。只误删 `data/app.db` 时，重新启动会从最近一份备份恢复。

不要删除整个 `data/` 目录，因为数据库、备份和缺陷图片都在里面。

## 运行

服务器使用 Docker Compose：

```bash
cd /home/wapiti/Anomaly_D
docker compose up -d --build
```

查看状态：

```bash
docker compose ps
```

查看日志：

```bash
docker compose logs -f monitor
```

公网地址：

```text
https://defectcenter.getnet.store
```

## RDK 登记请求

```http
POST /api/device-register
Content-Type: application/json
```

```json
{
  "hardware_serial": "308118a90a2d821a01daaac80000024",
  "hostname": "rdk-device",
  "local_port": 8001
}
```

返回的 `device_token` 由 RDK 本地保存。后续状态上报、命令轮询和命令确认都使用硬件序列号加 token 认证。
