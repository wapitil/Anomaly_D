# RDK Server

RDK Server 在设备本地运行，负责保存设备身份、接收测试缺陷，并把状态和图片上报到主服务器。

它可以独立运行，不依赖 `main.py` 或 PatchCore 检测器。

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

如果主服务器的 `app.db` 被删除，RDK 下次启动会用相同序列号重新登记，并自动保存新的 token。

## 本地数据

```text
rdk_server/data/identity.json        硬件序列号和 token
rdk_server/data/local.db             本地状态和缺陷记录
rdk_server/data/logs/                测试工具日志
```

视觉学习图片和异常图片不属于 RDK Server，分别保存在项目的
`data/normal_images/` 和 `data/defect_images/`；检测使用的 normal bank 位于
`models/current_memory_bank.npz`。

## 推荐运行方式

在项目根目录打开终端菜单：

```bash
python3 tools/run_tools.py
```

常用选项：

```text
1  启动或停止相机预览
2  开始拍照
3  启动或停止 RDK Server
4  上报测试缺陷
5  查看运行状态
0  退出
```

选择 `4` 时，如果 RDK Server 没有运行，菜单会自动先启动它。

## 单独运行

只启动 RDK Server：

```bash
python3 -m rdk_server.server
```

使用现有图片上报测试缺陷：

```bash
python3 -m rdk_server.report_defect scratch --image-path rdk_server/0130.jpg
```

配置文件是：

```text
rdk_server/local_config.json
```

正常情况下只需要确认 `server_url` 指向主服务器。
