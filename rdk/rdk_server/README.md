# RDK Server

RDK Server 在设备本地运行，负责保存设备身份、接收测试缺陷，并把状态和框选后的
检测结果图上报到主服务器。

生产环境由 `main.py` 在同一进程内启动 RDK Server，这样总服务器下发的停机、复机
命令可以直接交给设备主流程。不要同时独立启动两个服务占用 `8001`。

## 文件职责

| 文件 | 用途 |
| --- | --- |
| `server.py` | FastAPI 本地接口、SQLite 状态、设备登记、总服务端上报和命令轮询 |
| `client.py` | 视觉主流程调用的本地异常上报客户端 |
| `paths.py` | 本地服务数据目录 |
| `report_defect.py` | 使用示例图片模拟一次异常，供接口联调 |
| `local_config.json` | 当前设备的总服务端地址、本地端口和数据路径 |
| `local_config.example.json` | 配置模板 |

异常时间使用带设备时区的 ISO 格式，例如 `2026-08-04T15:20:30+08:00`，避免总服务端把北京时间误当作 UTC。

## 设备身份

RDK 从下面的位置读取硬件序列号：

```text
/proc/device-tree/serial-number
```

启动流程：

```text
读取硬件序列号
  -> 向主服务器登记
  -> 主服务器按序列号查询或创建设备
  -> 保存主服务器返回的 token
  -> 开始上报和轮询命令
```

同一台 RDK 的序列号不会变化，因此重复启动不会产生新设备。

如果主服务器的 `app.db` 被删除，RDK 检测到原 token 失效后会使用相同序列号
自动重新登记并保存新 token，不需要人工清理本地文件。

## 本地数据

```text
rdk_server/data/identity.json        硬件序列号和 token
rdk_server/data/local.db             本地状态和缺陷记录
rdk_server/data/logs/                测试工具日志
```

视觉学习图片和异常图片不属于 RDK Server，分别保存在项目的
`data/normal_training_images/` 和 `data/anomaly_images/`；检测使用的 normal bank 位于
`models/current_memory_bank.npz`。

## 状态重点

- 第一次异常会上报总服务端并锁定本地缺陷状态。
- 锁定期间继续收到的异常只保存本地样本，不重复上报。
- 总服务端下发 `stop` 时通知 `main.py` 停机并打开报警。
- 下发 `clear_alarm` 或 `resume` 时通知 `main.py` 复机。
- 重启后会把本地锁定状态和最近异常图片重新同步到总服务端。

## 推荐运行方式

在项目根目录打开终端菜单：

```bash
python3 tools/run_tools.py
```

常用选项：

```text
1  启动或停止相机调试台
2  开始拍照
3  启动或停止临时 RDK Server（仅调试）
4  上报测试缺陷
5  查看运行状态
0  退出
```

选择 `4` 时，如果 RDK Server 没有运行，菜单会自动启动临时服务；退出菜单时自动
停止。运行生产主程序前应先退出测试菜单。

## 单独调试

不启动设备主流程、只联调上报时，可以临时启动 RDK Server：

```bash
python3 -m rdk_server.server
```

模拟视觉程序使用 `docs/imgs/detection.jpg` 上报一次“布面异常”。本地 RDK Server
没有运行时会自动启动：

```bash
python3 -m rdk_server.report_defect
```

配置文件是：

```text
rdk_server/local_config.json
```

正常情况下只需要确认 `server_url` 指向主服务器。
