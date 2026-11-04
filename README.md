# Anomaly_D

布面瑕疵检测系统。代码按**跑在哪台机器上**分目录，一个分支（`main`）维护全部代码。

## 目录

| 目录 | 跑在哪 | 职责 |
| --- | --- | --- |
| `rdk/` | 产线 RDK 板 | 采集布面图像、PatchCore 异常检测、硬件报警、停机/复机、向总服务器上报 |
| `core/vision/` | 两边共用 | 算法核心：布面掩膜、PatchCore 特征库、BPU 特征提取、检测器、学习录制 |
| `pc/monitor/` | 云主机 | 总服务器（用户口中的 "PC"）：设备状态汇总、微信模板消息报警、手机端缺陷确认页 |
| `pc/training/` | 开发机 | 特征提取器编译脚本；训练入口见该目录 README |
| `cloud/` | 云主机 | 中转网页服务：接收瑕疵上报、WebSocket 推七寸屏、历史/审核/统计页面 |
| `tests/` | 任意 | 单元测试与示例图片（`tests/assets/`） |

## 两条数据链路

**报警确认链路**（`rdk` → `pc/monitor`）

```
rdk 检出缺陷 -> POST /api/device-reports -> 存状态 + 存图
             -> 生成 wechat ticket -> 服务号模板消息（链接带 device + ticket）
             -> 客户手机点开 / 页面 -> 停机 / 误报 / 恢复运行 -> 板端轮询指令执行
```

**现场显示链路**（摄像头 → `cloud`）

```
摄像头/板端 -> POST /api/defect -> MySQL 落库 + 离线队列
            -> WebSocket 推七寸屏 -> 网页端历史查询 / 人工审核 / 统计
```

## 启动

```bash
# 总服务器（含手机端页面）http://127.0.0.1:8000
cd pc/monitor && python main.py

# 中转网页服务（端口见 cloud/config.py）
cd cloud && python main.py

# 板端
python3 rdk/main.py
```

## 分支说明

`main` 由原来互不相干的两个分支合并而来：

- `Cloud_Main` → 现 `pc/monitor/` + `pc/training/`
- `RDK_Main` → 现 `rdk/` + `core/vision/`
- `cloud/` 的代码来自原先独立的本地仓库，其历史保存在远程分支 `cloud-legacy`

旧分支与 `backup/pre-restructure` 保留作回溯用，日常开发只看 `main`。
