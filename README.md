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

## 服务号指定用户发送保护

服务号模板消息每次请求必须指定一个 `touser`，项目不会调用群发接口，也不会
自动读取全部关注者。复制 `wechat_config.example.json` 为
`wechat_config.json` 后，只把明确选择的用户 OpenID 放入 `openids`。

发送保护分三步解除：

```json
{
  "enabled": false,
  "dry_run": true,
  "max_recipients": 1,
  "openids": ["唯一测试用户OpenID"]
}
```

1. `enabled=false`：完全不发送。
2. `enabled=true, dry_run=true`：只生成请求体，不调用微信。
3. 核对 `touser` 后设置 `dry_run=false`：只向 `openids` 中的用户发送。

接收人数超过 `max_recipients` 会直接报错；代码还禁止使用 `*` 或 `all` 作为
接收人。公司服务号的正式模板字段可能与测试号不同，拿到正式模板后必须同步
调整 `wechat_demo.py` 中的 `data` 字段。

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
