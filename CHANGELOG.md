# Changelog

## 未发布

- **五档状态与三色灯接入生产**：phase 升为唯一状态源，五档英文标识
  （`running` 检测中 / `alert` 发现异常 / `collecting` 采集中 / `stop` 停机 /
  `idle` 未检测，中文含义写在注释里）；`running`/`idle` 由任务状态自动同步。
  状态变化时打 `[状态]` 日志并驱动三色灯（绿常亮 / 红闪 / 绿闪 / 红常亮 /
  不亮），闪烁由主循环 tick 驱动；报警器逻辑不变（停机响、复机停）
- **灯控制下沉 device 层**：`device_gpio.py` 新增 `set_color` / `set_blink` /
  `tick_lights`（低电平点亮，红绿同亮为黄），全仓灯控制只有这一份代码
- **SelfCheck 自检状态机删除**（未被生产入口引用），RGB 引脚改为生产状态灯使用
- **日志分层与轮转**：状态变化加 `[状态]` 前缀、红外触发加 `[红外]`、
  采集进度加 `[采集]`；GPIO 原始触发、复机路径等细节降为 DEBUG（默认不显示）；
  新增 `logs/` 目录，`TimedRotatingFileHandler` 按天轮转、保留 10 天
- **任务契约基类**：新增 `task_detection/base.py`（`build` / `on_event` /
  `active` / `decide` / `close` 契约），InspectTask / CollectTask 继承，
  worker / dispatcher 标注类型，IDE 可跳转
- **worker 通知类型收敛**：`not_ready` / `start_failed` / `task_failed` /
  `collect_failed` 合并为单一 `task_error`（具体中文原因进 payload）；
  进一步的错误通道也合并——删除 `worker.error` 与 dispatcher 的
  `_read_error()`，线程最外层崩溃改走 `task_error` 通知（顺带补上原先
  线程主循环没有外层捕获的漏洞）。现在 worker 只有 `collect_done` /
  `task_error` 两种通知，异常结论的分数并入 `[状态]` 状态行，删掉重复的
  "检测到异常" warning
- **phase 命名**：`halted` 改名 `stop`
- **代码瘦身**：删除未被引用的一次性调试代码（`V4L2Controls` 类及配套正则、
  `RawMjpegStream.snapshot`）与 `backup/rdk_server/` 旧云端备份；状态不再有
  "内部 phase + 中文显示状态"两套，删掉 `_display_state` 翻译层，统一为一套英文 phase
- **目录架构按职责分层定稿**：入口层（`main.py` / `run_dispatch.py` / `run_worker.py`）
  与公共层（`config.py` / `version.py`）从 `deploy/` 移到根目录；原 `deploy/` 的
  `device_*` 设备层独立成顶层 `device/`；`efficientad/` 改名 `pc/`（PC 训练工具链），
  `bench/` 改名 `tools/`（板端评估压测）。每类目录按运行环境与职责划分，不再混放
- **板端工具脚本归位**：评估与压测脚本独立成 `tools/`（`evaluate_bin.py`、
  `bench_pipeline.py`），附使用说明与实测结果（`tools/README.md`）
- **流水线板端实测**：bench_pipeline 30 帧，首帧 867ms（流水线填充），
  稳态平均 **130.3ms/帧 ≈ 7.7 FPS**，较串行 400ms/帧（2.5 FPS）提升约 3 倍。
  三段重叠绕开了 CPU 后处理瓶颈，但不消除单帧延迟地板：BIN 推理 ~185ms
  依然是瓶颈，软件层面优化到此为止；并行时各段独占耗时因 CPU 争抢变长属正常现象

## v0.1.0 - 2026-11-30

首个里程碑：EfficientAD 三特征方案在 RDK X5 板端跑通，完成架构定稿与性能优化。

### 新增

- **EfficientAD 检测链路**：teacher / student / autoencoder 三特征 BIN（hbm_runtime）+ CPU 后处理，640×360 NV12 输入；阈值、掩码、画框全部配置化（`config/pipeline.json`）
- **检测流水线**：前处理 / BPU / 后处理三线程重叠执行，单帧吞吐从三段相加（~400ms）降为最慢一段（~185ms）；随趟启停（出发启动、到达/暂停即停）；`detect.pipeline: false` 可退回串行路径
- **BPU 双核调度**：`model.bpu_cores` 配置项；`evaluate_bin.py` 增加 `--bpu-cores` 参数供单/双核耗时对比
- **采集任务**：板端按趟采集正常图落 `data/normal/<时间戳>/` 并写 manifest.json，供开发机 GPU 重训（板端不再建库）
- **GPIO**：精简四信号原语（出发位 / 停车位 / 学习按钮 / 报警灯）+ `SelfCheck` 硬件自检状态机（三色灯仅自检时使用）
- **相机参数预设**：灯光/曝光在 `config/pipeline.json` 的 presets 中切换，支持 `--preset` 和环境变量覆盖
- **版本快照**：部署时 `git describe` 生成 VERSION，板端启动日志打印，排障可对版本
- **部署文档**：README 部署小节（板端前置检查 / rsync 同步 / 首跑验证）

### 结构

- 代码按 AGV08 风格组织：`deploy/`（`device_*` 设备层 + `run_*` 运行入口 + config/version）与 `task_detection/`（检测业务的一切），原 `pipeline/` 取消
- `efficientad/` 训练工具链定稿：common → train → export_onnx → verify_onnx → evaluate_bin，六步流程见 `efficientad/README.md`（含 hb_mapper yaml 重建模板）
- 模型资产统一到 `models/`：BIN + postprocess.npz + ONNX 三件套，换模型只动这一个目录

### 移除

- 旧 `pipeline/device.py`（含 RGB 三色灯生产代码；备份于 `backup/device.py.bak-20261127`）
- PatchCore 遗留脚本（evaluate_pc 等）、`video/raw`（842MB）、旧训练版本 v0–v3

### 验证记录

- 导出对齐：ONNX 与板端 BIN 特征 cosine ≥ 0.975（teacher 0.975 / student 0.997 / autoencoder 0.999）
- hbm_runtime 输出确认为 float，无需反量化；重构前后分数完全一致
- 板端单帧基线：prep ≈ 83ms，BIN ≈ 185ms（双核调度后待复测），后处理 ≈ 134ms
