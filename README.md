# Anomaly_D — 织网机布面异常检测

运行在 RDK X5 板端的布面异常检测程序。相机随布面往复扫描，EfficientAD 三特征模型逐帧
判异常；GPIO 事件驱动启停，异常帧留证并上报服务器，人工裁决后归档。

当前基线：`v0.2.0`（织网机 EfficientAD v1 协议）。

## 特性

- 五档状态机（检测中 / 发现异常 / 采集中 / 停机 / 未检测）驱动三色灯与报警器
- 出发/到达磁性开关控制逐趟检测，推理流水线随趟启停，不空转
- 异常帧留证、上报服务器，支持停机 / 复机 / 误报裁决
- 启动先与服务器绑定 MAC，未绑定不装配相机、不开始检测
- 1 秒轮询服务器命令，按 `command_seq` 去重
- 学习按钮触发正常图采集，供开发机重训

## 运行环境

- RDK X5，RDK OS ≥ 3.5.0（`hbm_runtime`、`Hobot.GPIO`、`cv2` / `numpy` 均为系统自带）
- Python 3.10（板端）
- 相机 `/dev/video0`；GPIO 按 BOARD 编号接线

## 快速开始

```bash
ssh root@<板端地址>
cd /root/Desktop/Anomaly_D
python3 main.py                              # 默认 config/pipeline.json
python3 main.py --config config/pipeline.json
```

启动后阻塞等待前端把本机 MAC 绑定到机台号（日志 `[网络] 等待前端绑定 ...`），
绑定完成才装配相机 / BPU、开始检测。`Ctrl-C` 退出。

部署：在开发机用 rsync 同步代码与模型到板端，排除 `.git` / `.venv` / `data` /
`__pycache__` / `pc/results` 等目录。`models/` 下 BIN 与 `postprocess.npz` 必须成对同步。

## 工作原理

进程分三个线程：

- `main.py`：装配入口，先绑定，再起线程
- `run_dispatch.py`：调度线程，唯一的 phase 状态机，接收 GPIO / 网络命令，推导五态灯
- `run_worker.py`：推理线程，唯一持有相机和 BPU，执行检测 / 采集任务

事件统一进 `events` 队列，GPIO 与服务器命令用同一套中文事件
（`出发` / `到达` / `停机` / `复机` / `学习请求`）。worker 只回两种通知：
`collect_done` / `task_error`。

推理流水线（`detect.pipeline: true`）：`prep(1) → BPU(2) → result(2)`，prep 丢旧保新，
结论不丢；板端稳态约 130ms/帧。关闭开关则退回串行。

## 配置

全部可调项在 `config/pipeline.json`：

| 段 | 内容 |
| --- | --- |
| `camera` | 设备、分辨率、fps；V4L2 控制项 `auto_exposure` / `exposure_time_absolute` / `gain`（按序写入并读回校验） |
| `gpio` | 学习 / 出发 / 到达 / 报警 / RGB 引脚（BOARD 编号） |
| `model` | BIN 模型与 `postprocess.npz` |
| `detect` | 阈值、resize / nv12 模式、边缘屏蔽、流水线开关 |
| `collect` | 采集趟数与间隔 |
| `timing` | 主循环 tick、帧间隔 `frame_interval` |
| `paths` | 数据根目录 |
| `server` | `base_url` + 四个接口路径、超时、轮询间隔 |

## 服务器通信

遵循《织网机 EfficientAD v1》协议，路径见 `server` 配置。身份一律用 MAC，
机台号由服务器维护，板端不保存、不缓存。失败只记日志，不影响检测主链路。

| 用途 | 接口 | 请求 |
| --- | --- | --- |
| 绑定 | `POST /api/v1/weaving/register` | `{mac, ip}`，等待前端绑定 |
| 状态 | `POST /api/v1/weaving/status` | `{mac, status}`：`learning` / `detecting` / `idle` |
| 异常上报 | `POST /api/v1/weaving/alarms` | multipart：`event_id` + `mac` + `captured_at` + `image` |
| 命令轮询 | `GET /api/v1/weaving/command` | `?mac=...`，取 `command` / `command_seq` |

命令映射：`stop` → 停机，`resume` / `false_alarm` → 复机。按 `command_seq` 去重，
相同序号不重复执行。

## 目录结构

| 路径 | 用途 |
| --- | --- |
| `main.py` | 板端入口：绑定、装配、收尾 |
| `run_dispatch.py` | 调度线程：phase 状态机 + 五态灯 |
| `run_worker.py` | 推理线程：唯一持有相机和 BPU |
| `config.py` | 配置加载与校验 |
| `uplink.py` | 服务器通信：绑定 / 上报 / 命令轮询 |
| `device/` | `device_camera.py` / `device_gpio.py` / `device_bpu.py` 设备层 |
| `task_detection/` | 任务契约、检测器、纯算法、留证归档 |
| `config/pipeline.json` | 唯一配置文件 |
| `models/` | BIN + `postprocess.npz`（运行时唯一模型目录） |
| `data/anomaly/` | `待确认` / `停机` / `误报` 三级归档 |
| `data/normal/` | 采集的正常图批次，含 `manifest.json` |
| `pc/` | 训练 / 导出 / 验证，仅开发机执行 |
| `tools/` | 单图评估、流水线压测、模拟服务器、联调脚本 |

## 检测与采集流程

1. 车离开出发位后，每 `frame_interval` 秒取一帧。
2. JPEG 解码、缩放到 640x360、转 NV12，送 BIN 得到 teacher / student / autoencoder 三特征。
3. CPU 侧按分位数做距离归一与插值，生成异常图，取最大值换算 0~1 分数。
4. 分数超阈值：保存待确认原图与叠加图，异常上报服务器，暂停本趟等裁决。
5. 收到停机 → 归档到 `data/anomaly/停机` 并响报警；收到复机 → 归档到 `data/anomaly/误报` 并恢复。

按学习按钮进入采集阶段，连续两趟采正常图到 `data/normal/<时间戳>/`，写 `manifest.json`
记录配置快照；结束自动回到检测。板端不训练，把批次拷回开发机用 `pc/train.py` 重训。

## 三天误报采集模式

`config/pipeline.json` 的 `detect.test_mode.enabled` 当前为 `true`。开启后检测仍在后台运行，
但异常不会暂停本趟、不会报警或上传；达到采样间隔的异常会保存原图和叠加图到
`data/anomaly/误报/<日期>/`，并在 `data/anomaly/误报/test_mode.jsonl` 追加分数、峰值和文件路径。
`sample_interval` 默认 1 秒，用于避免同一缺陷持续存在时重复灌入大量近似帧。
控制台只显示启动提示、车辆出发/到达、异常保存和每 30 秒运行心跳；每趟结束汇总检测帧数、
异常次数、保存张数和最高分。网络细节、文件路径和完整异常堆栈写入当天日志 `logs/YYYY-MM-DD.log`。

三天结束后关闭 `detect.test_mode.enabled`。重训前先复核 `data/anomaly/误报` 目录，确认无真实缺陷后
再作为正常样本；清单中的 `review_label` 仅表示测试期间的临时处置，不替代人工复核。

## 板端常驻运行

`deploy/anomaly-d.service` 提供开机自启和异常自动重启。首次部署在板端仓库目录执行：

```bash
sudo cp deploy/anomaly-d.service /etc/systemd/system/anomaly-d.service
sudo systemctl daemon-reload
sudo systemctl enable --now anomaly-d
```

查看精简运行日志：

```bash
journalctl -u anomaly-d -f -o cat
```

完整调试日志按天写入 `logs/YYYY-MM-DD.log`，保留最近 10 天。更新代码后重启服务：

```bash
sudo systemctl restart anomaly-d
```

## 开发与验证

板端工具（详见 `tools/README.md`）：

```bash
python3 tools/evaluate_bin.py <模型.bin> <图片目录> models/postprocess.npz --score-threshold 0.55
python3 tools/bench_pipeline.py --frames 30
python3 tools/mock_server.py          # 本地模拟服务器，联调用
python3 tools/test_uplink.py          # 绑定 / 上报 / 状态 / 取命令四步验证
```

开发机训练与导出（详见 `pc/README.md`）：`pc/train.py` → `pc/export_onnx.py` →
hb_mapper 转 BIN，新 BIN 与 `postprocess.npz` 一起放入 `models/`。
