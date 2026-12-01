# Huahong Vision Pipeline（EfficientAD）

运行在 RDK X5 的布面检测程序：GPIO 事件驱动，EfficientAD 三特征 BIN 推理 +
CPU 后处理，异常人工裁决后归档。PatchCore 版本已停用，实验基线见
`docs/x5_patchcore_experiment_summary.md`。

## 生产入口

```bash
cd /home/wapiti/Projects/Anomaly_D
python3 main.py
python3 main.py --preset lights_on          # 临时切换相机预设
python3 main.py --config config/pipeline.json
```

`main.py` 只做装配和收尾。目录组织按运行环境与职责分层：
入口（`main.py` / `run_dispatch.py` 调度主循环 / `run_worker.py` 推理线程）与公共层
（`config.py` / `version.py`）在根目录，设备层在 `device/`
（`device_camera.py` / `device_gpio.py` / `device_bpu.py` 三个设备模块），
检测业务的一切在 `task_detection/`（任务、检测器装配、纯算法、归档）。
BPU 推理用 `hbm_runtime`（RDK OS >= 3.5.0 板端自带，支持 featuremap 输出模型），
不再依赖 `hobot_dnn`。

## 部署（开发机 → RDK X5）

生产程序整体跑在板端，代码、配置、模型三者都要同步过去。

**1. 板端前置条件**（RDK OS ≥ 3.5.0，均为系统自带，无需 pip 安装）：

```bash
python3 -c "import hbm_runtime; print(hbm_runtime ok)"
python3 -c "import Hobot.GPIO; print(gpio ok)"
python3 -c "import cv2, numpy; print(cv2, cv2.__version__)"
```

**2. 同步代码与模型**（开发机执行，`<board>` 换成板端地址；rsync 前先打版本快照，VERSION 会随代码同步，板端启动时打印）：

```bash
git describe --tags --always --dirty > VERSION
```
排除训练数据和开发专用目录，板端不需要它们）：

```bash
rsync -av --delete \
  --exclude ".git" --exclude ".venv" --exclude ".planning" \
  --exclude "backup" --exclude "video" \
  --exclude "pc/results" --exclude "data/batch_one" \
  --exclude "__pycache__" \
  ./ wapiti@<board>:/home/wapiti/Projects/Anomaly_D/
```

`models/` 里的 ONNX（约 31MB）板端用不到，如需精简可在板端删除，
或同步时加 `--exclude "models/*.onnx"`。

**3. 板端首跑验证**（按顺序，都过了再整机跑）：

```bash
# 单图评估：验证 BIN + postprocess.npz 配对、hbm_runtime 输出 dtype 为 float
python3 tools/evaluate_bin.py models/efficientad_s_features_bayese_640x360_nv12.bin \
  data/eval_images models/postprocess.npz --score-threshold 0.55

# 整机：先接相机和 GPIO，默认关灯预设
python3 main.py
```

首跑重点看日志三处：相机预设写入是否全部读回校验通过、hbm_runtime
首帧有无 dtype/形状报错、异常归档目录是否正常创建。

**4. 开机自启（可选，暂未配置）**：稳定后可用 systemd user service
拉起 `python3 main.py`，配置样例后续补。

## 检测性能

板端实测（evaluate_bin）：prep ≈ 83ms，BIN ≈ 185ms，后处理 ≈ 134ms，
串行合计 ≈ 400ms/帧。两个开关都在 `config/pipeline.json`：

- `detect.pipeline: true`——三段流水线：前处理 / BPU / 后处理三线程重叠，
  板端实测稳态吞吐 **130ms/帧 ≈ 7.7 FPS**（串行 400ms/帧 ≈ 2.5 FPS）。
  `false` 退回串行。
- `bpu_cores` 调度参数经板端实测无收益（默认已吃满双核，BIN ≈185ms 持平），
  配置中已移除；代码保留该能力，换模型后如需可再启用。

流水线随趟启停（出发启动，到达 / 异常暂停即停），不空闲空转。
单帧时间降下来后可把 `timing.frame_interval` 从 0.5 往下调（如 0.25），
同一趟布面扫的帧数接近翻倍。

流水线不用相机也能测：图片目录当帧源跑真实三段流水线（与 evaluate_bin
共用同一批图片）：

    python3 tools/bench_pipeline.py --frames 30

输出每帧 wall time；稳态均值应接近或优于 BIN 耗时，首帧是流水线
填充会慢。板端评估与压测脚本统一在 `tools/`，详见 `tools/README.md`。
整机验证再看日志"检测流水线已启动"与异常日志耗时。

## 配置与灯光

所有可调参数集中在 `config/pipeline.json`：

- `camera.presets`：V4L2 控制项集合。默认 `lights_off`（2ms 曝光 + gain 100）
  和 `lights_on`（10ms 曝光 + gain 60）。可直接编辑或在文件里新增预设，
  用 `--preset` / `ANOMALY_PRESET` 切换。
- `detect.threshold`：分数阈值；`detect.mask`：四角/边缘屏蔽尺寸；
  `detect.resize`、`detect.nv12_mode`：预处理方式。
- `gpio`：BOARD 引脚；`timing`：主循环、心跳和帧间隔。

相机控制项在起流前写入并读回校验，超量程/读不回会在日志中告警。

## 硬件自检

`device/device_gpio.py` 里带一个 `SelfCheck` 状态机：依次驱动报警器、三色灯
（RGB 引脚只在自检里用，生产代码不碰），再等出发位/停车位/学习开关的
电平变化；输出项由人确认，超时即失败。

```python
from pipeline.gpio import SelfCheck

check = SelfCheck(config["gpio"])
check.start()
check.snapshot()          # 轮询进度
check.confirm("alarm", True)   # 人工确认输出项
```

## 目录

按运行环境与职责分层，四类目录各司其职：

| 层 | 路径 | 用途 |
| --- | --- | --- |
| 入口 | `main.py` | 板端进程装配入口 |
| 入口 | `run_dispatch.py` | 调度主循环：四阶段状态机（检测/异常/停机/采集） |
| 入口 | `run_worker.py` | 推理线程：唯一持有相机和 BPU |
| 公共 | `config.py` | 配置加载与校验（读 `config/pipeline.json`） |
| 公共 | `version.py` | 从 `VERSION` 文件读取版本，启动时打印 |
| 设备 | `device/device_camera.py` | V4L2 相机层 + 曝光预设下发 |
| 设备 | `device/device_gpio.py` | GPIO 原语 + `SelfCheck` 硬件自检状态机（RGB 仅自检用） |
| 设备 | `device/device_bpu.py` | hbm_runtime 封装、NV12 打包、三特征输出整理 |
| 业务 | `task_detection/inspect.py` | 检测任务：一帧一结论，异常后暂停本趟 |
| 业务 | `task_detection/collect.py` | 采集任务：采正常图供 GPU 重训，不再在板端建库 |
| 业务 | `task_detection/detector.py` | 检测器：装配 BPU + 相机 + 后处理 |
| 业务 | `task_detection/postprocess.py` | 纯算法：异常图/分数/阈值/画框 |
| 业务 | `task_detection/archive.py` | 留证与三级归档（待确认/停机/误报） |
| PC 工具 | `pc/` | 训练 / 导出 / 验证，只在开发机执行，不参与板端运行 |
| 板端工具 | `tools/` | 单图评估与流水线压测，只在板端执行，不参与整机流程 |
| 资产 | `models/` | BIN 模型 + 同 checkpoint 的 `postprocess.npz`（运行时唯一模型目录） |
| 资产 | `pc/results/onnx_features/` | 导出中间产物：ONNX 与当时生成的 npz（以 `models/` 为准） |
| 数据 | `data/anomaly/` | `待确认` / `停机` / `误报` 三级归档 |
| 数据 | `data/normal/` | 采集的正常图批次，含 `manifest.json` |

## 检测流程

1. 车离开出发位后，每 `frame_interval` 秒取一帧。
2. JPEG 解码、缩放到 640x360、转 NV12，送 BIN 得到 teacher/student/autoencoder 三个特征。
3. CPU 侧按分位数做距离归一与插值，生成 640x360 异常图，取最大值换算 0~1 分数。
4. 分数超阈值时保存待确认原图和叠加图，暂停本趟等待裁决。
5. 收到停机 -> 归档到 `data/anomaly/停机` 并亮报警灯；
   收到复机 -> 归档到 `data/anomaly/误报` 并恢复检测/本趟。

## 采集与重训

按学习按钮后进入采集阶段，连续两趟（趟数可配置）采正常图到
`data/normal/<时间戳>/`，写 `manifest.json` 记录相机预设与配置快照。
采集结束自动回到检测。板端不训练、不建库；换布或调参时把该批次拷回开发机，
用 `pc/train.py` 重训 student，再走导出/量化流程生成新 BIN 和 `postprocess.npz`，两个文件一起放入 `models/`。

## PC 侧脚本（在开发机执行）

```bash
cd pc
python train.py --max-steps 20000
python export_onnx.py --checkpoint <ckpt>
# PC 端验证导出一致性（可选）：python verify_onnx.py --checkpoint <ckpt>
# hb_mapper 转 BIN 的配置与命令见 pc/README.md
```

## 板端单图验证

```bash
python3 tools/evaluate_bin.py \
  models/efficientad_s_features_bayese_640x360_nv12.bin \
  data/eval_images \
  models/postprocess.npz \
  --score-threshold 0.55
```
