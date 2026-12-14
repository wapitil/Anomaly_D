# Anomaly_D — 织网机布面异常检测

运行在 RDK X5 板端的布面异常检测程序。相机随布面往复扫描，EfficientAD 模型逐帧检测；
GPIO 事件控制每趟检测的启停，异常帧留证并按配置上报服务器。

**当前状态：三天误报采集模式已开启。** 检测正常运行，异常只保存图片，不停车、不报警、不上报。

## 1. 板端日常操作

板端仓库固定为 `/root/Desktop/Anomaly_D`，程序由 systemd 常驻管理，不需要手动运行 `python3 main.py`。

### 查看运行状态

```bash
systemctl status anomaly-d --no-pager
```

正常状态应显示 `active (running)`。仅看到进程存在不代表检测正常，还要确认日志中已完成服务器绑定、等待车辆出发。

### 查看实时日志

```bash
journalctl -u anomaly-d -f -o cat
```

按 `Ctrl-C` 退出日志查看，不会停止检测。实时输出不带重复时间戳，例如：

```text
[测试] 采集已启动：阈值 0.90，异常只留图片，不停车、不报警、不上报
[检测] 等待车辆出发
[检测] 车辆出发，开始检测
[采集] 发现异常：分数 0.923，已保存第 1 张
[检测] 运行中：已检测 150 帧，异常 2 次，保存 2 张，最高分 0.934
[检测] 车辆到达：检测 300 帧，异常 3 次，保存 3 张，最高分 0.941
```

完整调试信息按天写入：

```text
logs/YYYY-MM-DD.log
```

保留最近 10 天，旧版 `logs/run.log` 不再写入。

### 重启、停止与启动

```bash
# 重启：修改代码或配置后使用
sudo systemctl restart anomaly-d

# 停止检测
sudo systemctl stop anomaly-d

# 启动检测（不影响原有开机自启配置）
sudo systemctl start anomaly-d

# 确认是否开机自启
systemctl is-enabled anomaly-d

# 确认当前是否运行
systemctl is-active anomaly-d
```

修改 `config/pipeline.json` 后必须执行 `restart` 才会生效。

## 2. 首次部署与更新

### 首次安装常驻服务

以下命令只在板端仓库目录执行。如果服务已安装，日常更新不需要重复 `cp`。

```bash
cd /root/Desktop/Anomaly_D
git pull --ff-only origin main
sudo cp deploy/anomaly-d.service /etc/systemd/system/anomaly-d.service
sudo systemctl daemon-reload
sudo systemctl enable --now anomaly-d
```

服务以 `root` 用户运行，工作目录为 `/root/Desktop/Anomaly_D`，支持：

- 开机自动启动；
- 进程异常退出后 3 秒自动重启；
- `Ctrl-C` 或 `systemctl stop` 主动停止；
- 实时消息写入 journal，完整记录写入当天日志文件。

### 日常更新代码

```bash
cd /root/Desktop/Anomaly_D
git status                 # 确认没有本地修改
git pull --ff-only origin main
sudo systemctl restart anomaly-d
journalctl -u anomaly-d -n 30 --no-pager -o cat
```

若 `git pull --ff-only` 提示分叉或本地修改，先停止服务并检查本地改动，不要直接强制重置。
不要用 `rsync --delete` 覆盖整个仓库；`data/`、`logs/` 和本地配置不能被代码更新覆盖。

## 3. 当前检测模式

### 三天误报采集模式

配置位置：

```json
"test_mode": {
  "enabled": true,
  "sample_interval": 1.0,
  "report_interval": 30.0
}
```

开启后的行为：

1. 检测照常运行，每帧计算异常分数。
2. 分数超过 `detect.threshold`（当前为 `0.90`）即视为异常。
3. 异常不暂停本趟、不报警、不上报服务器。
4. 每 1 秒最多保存一次异常样本，避免同一缺陷产生大量近似帧。
5. 每 30 秒输出运行心跳，每趟结束输出检测帧数、异常次数、保存张数和最高分。

保存位置：

```text
data/anomaly/误报/
├── YYYY-MM-DD/
│   ├── *.jpg                       # 异常原图
│   └── *_comparison.jpg            # 原图与异常热力图二联图
└── test_mode.jsonl                 # 分数、阈值、峰值、文件路径等清单
```

三天结束后，将 `detect.test_mode.enabled` 改为 `false`，然后：

```bash
sudo systemctl restart anomaly-d
```

重训前必须人工复核 `data/anomaly/误报/`，剔除真实缺陷。清单中的 `review_label` 只是测试期间的临时标记，不代表已经完成复核。

### 正式检测模式

`test_mode.enabled` 为 `false` 时：

1. 分数超过阈值后保存原图和叠加图。
2. 异常上报服务器，检测暂停等待裁决。
3. 服务器下达 `stop`：归档到 `data/anomaly/停机/` 并响报警。
4. 服务器下达 `resume` 或 `false_alarm`：归档到 `data/anomaly/误报/` 并恢复检测。

### 正常图采集

按下学习按钮后进入采集阶段，默认连续两趟、每 0.5 秒保存一张正常图：

```text
data/normal/<时间戳>/
```

每批包含 `manifest.json`，记录采集配置。结束后自动回到检测。板端不执行训练，批次需拷回开发机处理。

## 4. 工作原理

进程由两个工作线程组成：

- `run_dispatch.py`：调度与唯一状态机，处理 GPIO 和服务器命令，驱动五态灯。
- `run_worker.py`：推理与采集，唯一持有相机和 BPU。
- `main.py`：完成服务器绑定、线程装配和退出清理。

事件统一进入队列，包括 `出发`、`到达`、`停机`、`复机`、`学习请求`。worker 只回报采集完成或任务错误。

单帧处理流程：

```text
相机帧 → 缩放至 640×360 → NV12 → BPU 三特征
      → teacher/student/autoencoder 距离归一 → 异常图
      → 最大分数与阈值比较 → 留证 / 上报 / 采集
```

启用 `detect.pipeline` 时，预处理、BPU 推理和结果处理流水线并行，预处理丢旧保新、检测结论不丢。
关闭该开关后退回串行处理。

## 5. 配置说明

唯一配置文件为 `config/pipeline.json`。

| 配置段 | 用途 |
| --- | --- |
| `camera` | 相机设备、分辨率、帧率和曝光控制 |
| `gpio` | 学习、出发、到达、报警和 RGB 灯的 BOARD 编号引脚 |
| `model` | BIN 模型和 `postprocess.npz` 后处理常量 |
| `detect.threshold` | 异常判定阈值，范围 0～1，当前为 `0.90` |
| `detect.mask` | 边缘、角部等区域的异常屏蔽 |
| `detect.bright_spot` | 局部亮斑过滤参数 |
| `detect.test_mode` | 误报采集模式、采样间隔、心跳间隔 |
| `detect.pipeline` | 是否启用推理流水线 |
| `collect` | 正常图采集趟数和保存间隔 |
| `timing` | 主循环周期和检测帧间隔 |
| `paths.data_dir` | 数据根目录 |
| `server` | 服务器地址、接口路径、超时和命令轮询间隔 |

BIN 与 `postprocess.npz` 必须来自同一次训练和标定，更换模型时需成对更新。

## 6. 运行环境与目录

### 环境要求

- RDK X5，RDK OS ≥ 3.5.0。
- 板端系统自带 Python 3.10、`hbm_runtime`、`Hobot.GPIO`、OpenCV 和 NumPy。
- 默认相机 `/dev/video0`，GPIO 按 BOARD 编号接线。
- 程序启动后先与服务器绑定 MAC，未完成绑定不会装配相机和 BPU。

### 主要目录

| 路径 | 用途 |
| --- | --- |
| `main.py` | 启动入口、服务器绑定和线程管理 |
| `run_dispatch.py` | 状态机、事件调度和灯光控制 |
| `run_worker.py` | 相机/BPU 持有者，执行检测与采集 |
| `config.py` | 配置加载与校验 |
| `uplink.py` | 服务器绑定、状态、上报和命令轮询 |
| `device/` | 相机、GPIO、BPU 驱动 |
| `task_detection/` | 检测器、后处理、任务和归档 |
| `config/pipeline.json` | 板端唯一运行配置 |
| `models/` | 板端 BIN 和后处理常量 |
| `data/anomaly/` | `待确认`、`停机`、`误报` 图片归档 |
| `data/normal/` | 正常图采集批次 |
| `logs/` | 按日期保存的完整运行日志 |
| `deploy/anomaly-d.service` | systemd 常驻服务配置 |
| `pc/` | 开发机训练、导出和验证 |
| `tools/` | 板端评估、压测和服务器联调工具 |
| `docs/` | 调度器与 GPIO 详细说明 |

## 7. 服务器通信

遵循《织网机 EfficientAD v1》协议，以 MAC 作为设备身份，机台号由服务器维护。

| 用途 | 接口 |
| --- | --- |
| 绑定 | `POST /api/v1/weaving/register` |
| 状态 | `POST /api/v1/weaving/status` |
| 异常上报 | `POST /api/v1/weaving/alarms` |
| 命令轮询 | `GET /api/v1/weaving/command` |

命令按 `command_seq` 去重，相同序号不会重复执行。通信失败只记录日志，不中断本地检测主链路。
测试采集模式不发送异常上报，但绑定、状态和命令轮询仍正常执行。

## 8. 故障排查

### 服务未运行

```bash
systemctl status anomaly-d --no-pager
journalctl -u anomaly-d -n 80 --no-pager -o cat
```

检查当天 `logs/YYYY-MM-DD.log` 中的完整错误和堆栈。

### 一直等待前端绑定

确认服务器已启动，并将板端 MAC 绑定到正确机台。绑定成功前不会进入检测。

### 没有检测心跳

依次检查：

1. 日志是否显示“车辆出发”；
2. 出发 GPIO 是否触发；
3. BPU 或相机是否报错；
4. 若心跳存在但一直“异常 0 次”，查看“最高分”判断是低于阈值还是模型未触发。

### 修改配置后没有生效

```bash
sudo systemctl restart anomaly-d
```

### 数据保存在哪里

- 测试采集异常：`data/anomaly/误报/`
- 正式检测待确认：`data/anomaly/待确认/`
- 停机异常：`data/anomaly/停机/`
- 正常图批次：`data/normal/`
- 测试采集清单：`data/anomaly/误报/test_mode.jsonl`

## 9. 开发与验证

板端工具详见 `tools/README.md`：

```bash
python3 tools/evaluate_bin.py <模型.bin> <图片目录> models/postprocess.npz --score-threshold 0.55
python3 tools/bench_pipeline.py --frames 30
python3 tools/mock_server.py
python3 tools/test_uplink.py
```

开发机训练、导出与转换详见 `pc/README.md`，一次运行即可完成：

```text
pc/run_pipeline.py：分层抽样 → 训练 → ONNX + npz → hb_mapper 转 BIN
```

产物在 `data/model/<训练时间>/`，`data/model/latest` 指向最新一次。把新 BIN 与
对应 `postprocess.npz` 一起部署到板端 `models/`（文件名需与 `config/pipeline.json`
的 `model.bin` / `constants` 一致），重启服务后生效。
