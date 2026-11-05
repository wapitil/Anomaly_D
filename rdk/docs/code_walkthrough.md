# Anomaly_D 代码讲解

> 写给自己的回顾文档：恢复对整个项目的记忆，方便接下来改代码。
> 依据 2026-11 的代码现状整理，与各目录 README 互补，重点是 README 没讲的"内部怎么运作"。

---

## 1. 项目是什么

部署在**地平线 RDK 工控板**上的布面缺陷检测系统（华虹项目）。检测布匹表面的异常，异常时联动硬件报警，并把结果上报总服务端。

核心思路是 **PatchCore 异常检测**：

1. 对正常布面做两趟学习，提取 patch 级特征建立 normal bank；
2. 正式检测时同样提取特征，每个 patch 到 normal bank 找最近邻；
3. 最远距离超过学习时自动标定的阈值 → 判定异常。

系统由四条流水线咬合：**视觉检测**（vision/）、**硬件事件**（hardware/）、**本地服务与上报**（rdk_server/）、**总调度**（main.py）。

### 模块关系

```text
                    总服务端（另一台机器）
                        ↑ 上报/轮询命令
┌───────────────────────┼─────────────────────────────┐
│  RDK 工控板            ↓                             │
│  main.py（唯一生产入口，主循环 + 事件队列 Queue）       │
│   ├─ rdk_server/server.py  ← 同进程后台线程启动        │
│   │    FastAPI :8001、SQLite 状态、命令轮询            │
│   ├─ hardware/device.py    ← 3 个 GPIO 监听线程       │
│   └─ VisionDetector（vision/detect.py）               │
│        ├─ fabric.py      布面 mask 生成               │
│        ├─ bpu.py         常驻 C++ 子进程提特征        │
│        └─ patchcore.py   特征融合 + 最近邻评分        │
└───────────────────────────────────────────────────────┘
```

### 一帧数据的流向（检测中）

```text
摄像头 1920x1080 MJPG
  → find_fabric_mask：缩到 320x180，LAB 颜色分割出布面 mask
  → make_context_image：布面 + 有限上下文 → 模型输入图
  → BPU C++ 子进程：ResNet18 输出 layer2 (1,128,23,40) / layer3 (1,256,12,20)
  → make_patch_embeddings：3x3 均值池化 + 上采样 + 通道拼接 → (920, 384)
  → 只取 mask 内有效 patch（≥40 个才检测）
  → ExactNearestIndex.search：到 normal bank 的最近邻距离
  → score = 最大距离，> threshold → 异常
  → 保存三联图到 待确认/，上报本地 FastAPI → 转发总服务端
```

### 关键固定参数

| 参数 | 值 | 位置 |
| --- | --- | --- |
| 模型输入尺寸 | 320x180 | `bpu.py` IMAGE_WIDTH/HEIGHT |
| 取图周期 | 0.5 秒 | `train.py` CAPTURE_INTERVAL |
| patch 网格 | 40 列 x 23 行 = 920 | `patchcore.py` |
| patch 特征维度 | 384（128+256） | `patchcore.py` |
| 特征提取模型 | `models/resnet18_180_320_featuremap_accuracy.bin` | `bpu.py` DEFAULT_MODEL_PATH |
| 建库采样率 | 10%（coreset_ratio） | `patchcore.py` |
| 阈值放大系数 | 1.10（threshold_scale） | `patchcore.py` |
| 布面最少占比 | 0.80 | `train.py` / `detect.py` |
| 最少有效 patch | 40 | `train.py` / `detect.py` |
| 本地服务端口 | 8001 | `rdk_server/local_config.json` |

---

## 2. main.py —— 主循环与状态机

`main.py` 是唯一生产入口，单线程事件循环。**所有**事件（GPIO 触发、总服务端命令）都汇入同一个 `event_queue`，四个后台线程只负责往队列里放事件，状态处理全部在主循环里。

### 启动流程（`main()` 开头）

1. `start_local_server_in_background()`：同进程后台线程启动 FastAPI 服务，把 `event_queue` 交给它（服务收到命令后往队列里放"停机"/"复机"）。
2. `check_all_device(event_queue)`：初始化 GPIO 并启动硬件监听线程。
3. 读 SQLite：如果上次是停机状态（`local_device_is_stopped()`），直接 `alarm_on()` 且不启动检测器，等总服务端下发复机命令——**断电重启不会丢停机状态**。
4. 否则 `start_detector_if_ready()`：`models/current_memory_bank.npz` 存在才启动检测器，不存在则只打 warning（新设备首次部署还没学习过时就是这种状态）。

### 五个状态变量（互斥关系是理解主循环的关键）

| 变量 | 含义 | 谁置位 / 谁复位 |
| --- | --- | --- |
| `learning_active` | 学习流程进行中 | "学习请求"置位；两趟完成或停机复位 |
| `detection_trip_active` | 本趟检测进行中（开始限位→停止限位之间） | "开始限位"置位；"停止限位"复位 |
| `detection_paused` | 检出异常后本趟暂停 | 首个异常置位；"复机"复位 |
| `machine_stopped` | 整机停机 | "停机"置位；"复机"复位 |
| `pending_anomaly` | 已上报但未分类的异常 | 检出异常时保存；停机/复机时归档消费 |

### 事件处理分支

**"停机"**（来自总服务端命令）：把 `pending_anomaly` 归档到 `anomaly_images/停机/`（真异常）；学习中的直接中止（`normal_recorder.close()`，需重新学习）；关闭检测器释放摄像头；`alarm_on()`；`machine_stopped = True`。已是停机状态则只做归档，不重复动作。

**"复机"**：把 `pending_anomaly` 归档到 `anomaly_images/误报/`（操作员判误报）；`alarm_off()`；从停机恢复时重启检测器、清掉 `detection_paused`，下一帧立即重新检测。注意：**复机归档到"误报"是硬编码行为**，不区分真实误报还是漏检后人工复机。

**"学习请求"**（来自学习按钮或 flag 文件）：学习与检测共用一个摄像头，所以先 `stop_detector()` 释放摄像头；`archive_current_bank()` 把当前 bank 改名为 `previous_memory_bank.npz`（回退用）；`normal_recorder.prepare_learning()` **清空** `normal_training_images`、`learning_inspection_images` 并提前打开摄像头预热。

**"开始限位"**（布匹到位，开始继电器 pin3）：两种含义——学习模式下（`learning_active` 且未在采集中）触发本趟采集 `start_recording()`；检测模式下（检测器已启动且未暂停）置 `detection_trip_active` 开始检测。**两者都不满足时（如复机后检测器还没起好、或本趟采集中）事件被静默忽略**。

**"停止限位"**（布匹结束，pin5）：学习模式下 `finish_trip()` 结束本趟；两趟都完成 → `learning_active = False` → `build_normal_bank()` 建库 → 重启检测器。建库是同步的，期间不响应其它事件。两趟对应布匹两次经过相机视野（各触发一次开始限位），第二趟之间没有别的动作。

### 定时取图的写法

学习和检测共用一套"固定周期"模式：`next_time += 0.5`，如果已经落后于当前时间（处理耗时超过 0.5s）就重置为 `now + 0.5`，避免连拍追赶。主循环空闲时 `sleep(0.005)`。

### 检测周期内的暂停逻辑

本趟第一次检出异常后：`pending_anomaly = result`，`detection_paused = True`——**同一趟不再继续检测**，等操作员通过总服务端下发停机（真异常）或复机（误报）。这是"一票停机"设计。

可开关项：`run_detection_cycle` 里的 `save_low_fabric_images()` 和两个事件分支里的 `save_anomaly_images()` 都标注了"不需要时可直接注释"，是归档功能的开关。

---

## 3. vision/ —— 视觉算法

### 3.1 fabric.py：布面 mask 生成（最复杂的一个文件）

目标：一张 1920x1080 原图 → 320x180 小图 + 布面 mask + 边界模式。核心入口 `find_fabric_mask()`，链路如下：

1. **缩小**：`cv2.resize` 到 320x180（INTER_AREA），所有后续处理都在小图上做。
2. **LAB 颜色采样**：在 3 个固定取样点 `DEFAULT_FABRIC_POINTS = ((480,540),(960,540),(1440,540))`（1920x1080 坐标系，一条水平线）附近取 5x5 区域的中位 LAB 颜色。学习过的话用 `reference_colors`（bank 里存的）匹配最近的取样点做锚点，没学过就现场 `select_consistent_samples()`：找颜色最接近的一对，把距离 ≤ `max(8, 0.75*threshold)` 的点都留下——剔除落在背景上的取样点。
3. **颜色分割** `make_color_mask()`：每个像素到参考颜色的 LAB 距离平方 ≤ threshold² → 255。threshold 学习时自动标定（见下）。
4. **形态学清理** `clean_mask()`：开运算 3x3 去白点，闭运算 5x5 填黑点。
5. **只留取样点所在连通域** `keep_fabric_area()`：从有效取样点 flood fill，只保留那一块布；取样点全失效时退回最大连通域。
6. **边界整形**：三种出口模式——
   - `全布`：布面占比和边框占比都 ≥ 0.99，mask 直接返回 None（整图参与）；
   - `直线边界`：`straighten_edge()` 对 mask 轮廓点用 `cv2.fitLine`(DIST_HUBER) 拟合直线，往布面内侧平移到最边缘点（含 safety_margin），生成一条直线分割的干净 mask——**布边锯齿、毛边都被直线切掉**，这是主力模式；
   - `颜色边界`：直线拟合失败时的兜底，`shrink_color_mask()` 按椭圆核腐蚀收缩 mask。

**mask 约定**：255 = 真实布面（参与评分），0 = 背景。mask 为 None 时等价全 255。

**`make_context_image()` —— 模型输入的上下文补齐**：卷积需要感受野，纯布面贴到纯色背景上会产生假边缘特征。做法：布面像素原样保留；mask 外先填 `MODEL_MEAN_BGR`（模型均值色）；距边界 128px 以内的"上下文带"优先用**沿拟合直线的镜像反射**填充（`fit_mask_edge()` 拟合边缘法线，镜像取样），镜像覆盖不到的用 `cv2.inpaint`(TELEA) 补。这些上下文 patch 最后不参与评分（由 mask 控制）。

**颜色阈值自动标定** `estimate_color_threshold()`：对当前画面做颜色距离图，取 99.5 分位数 + 2.0 余量，夹在 [8, 80]。学习时取 5 帧的中位数。

### 3.2 train.py：两趟学习采样

`NormalSampleRecorder`（`main.py` 持有）驱动学习流程：

- `prepare_learning()`：清空 `normal_training_images`（含 masks）**和** `learning_inspection_images` 的旧内容、开摄像头（1920x1080/MJPG/60fps，`configure_camera()` 里 `cap.set` 的配置值）、预热 5 帧（保证限位触发后首帧不卡）。
- `start_recording()`：开始限位后**延迟 11 秒**才开始记录（`start_delay_seconds`，等布面稳定），期间只 `grab()` 不 `read()`。
- `capture_once()`（主循环每 0.5s 调一次）：前 5 帧做颜色标定（估算 threshold + 聚类出 `fabric_colors` 参考色），之后每帧走 `_save_frame()`。
- `_save_frame()`：`find_fabric_mask` → `make_output_pair` 得到模型图和 mask → 算有效 patch 数；**布面占比 < 0.80 或有效 patch < 40 的帧直接丢弃**；合格帧存两份：`normal_training_images/normal_XXXX.png` + `masks/` 同名 mask（建库用），以及 `learning_inspection_images/trip_XX/frame_XXXX_模式.png`（人工检查用，不建库）。
- `finish_trip()`：停止限位后结束本趟；一帧都没记录（还在标定期就结束）则不计趟数、重置标定状态。`learning_trips=2`，两趟之间等下一次开始限位。

### 3.3 patchcore.py：建库与最近邻

- **特征融合** `make_patch_embeddings(layer2, layer3)`：layer2 (1,128,23,40) 和 layer3 (1,256,12,20) 各做 3x3 均值池化（关注纹理，池化不改变 shape）；layer3 线性插值放大到 23x40；通道拼接 → (920, 384)。
- **有效 patch 网格** `make_valid_patch_grid(mask)`：在 920 个 patch 中心点采样 mask，得到 bool 网格——只取 mask 内的 patch 参与建库/评分。
- **最近邻索引** `ExactNearestIndex`：精确欧氏最近邻（不是近似 ANN）。用平方距离展开式 `||q-n||² = ||q||²+||n||²-2q·n` + 按 4096 行分块的矩阵乘法算全部距离，每行取最小。`search()` 返回每个 query patch 的最近邻距离。chunk 化是为了控制内存峰值。
- **建库** `build_normal_bank()`：
  1. 逐张读训练图 + mask，BPU 提特征，只留有效 patch；
  2. 所有特征拼接（约 5 万条量级）；
  3. **coreset 采样 10%**（`np.random.default_rng(20260727)` 固定种子，可复现）；
  4. **阈值标定** `_calibrate_threshold()`（只在 `build_normal_bank()` 内部调用）：留一法——每张训练图的有效 patch 到"剔除自己"后的 bank 找最近邻，取全部最大距离 × `threshold_scale`(默认 1.10) 作为异常阈值（正常布面自己跟自己的最大差异，再放大 10%）。返回值就是 npz 里的 `threshold` 字段。**想改异常灵敏度：改 `threshold_scale` 参数即可，检测侧不用动**——`detect.py` 只读 bank 里的 threshold。
  5. `np.savez_compressed` 存 `current_memory_bank.npz`：`normal_features`、`threshold`、`color_threshold`、`fabric_colors`、`feature_layer`、`input_preprocessing`。先写 `.tmp.npz` 再 rename，原子替换防半截文件。注意 `feature_layer`/`input_preprocessing` 目前**只写不校验**——`detect.py` 的 `load()` 并没有读这两个字段做版本检查，它们是留给将来的人工标识。

### 3.4 bpu.py：常驻 C++ 子进程

模型推理不走 Python，而是由 `BpuFeatureExtractor` 管理一个**常驻 C++ 子进程**（`vision/hb_feature_extractor`，源码 `hb_feature_extractor.cpp`，部署时 `bash vision/build_extractor.sh` 编译）。模型只在子进程启动时加载一次到 BPU，避免每次推理重新加载。

通信协议（文本行 + 临时文件）：

```text
启动        Python: Popen([extractor, model_path])，等子进程输出 "PATCHCORE_READY"
每次推理    Python 写一行: "<input.bin 路径>\t<输出前缀>\n" 到 stdin 并 flush
            （input.bin 是 image_to_model_tensor() 写出的 float32 NCHW 张量，
              RGB / 255 / ImageNet mean-std 归一化）
            子进程调 hbDNNInfer()，把 layer2/layer3 写成 .layer2.bin / .layer3.bin
            Python 收到 "PATCHCORE_OK" 后 np.fromfile 读回 (1,128,23,40)/(1,256,12,20)
退出        Python 写 "QUIT\n"，wait() 回收
```

细节：`threading.Lock` 保证一次只有一张图在推理；每次请求用递增序号命名临时文件，用完即删；`TemporaryDirectory` 兜底清理。`detect_once` 的每一帧、建库的每一张图都走这一个进程。

**失败处理**：子进程崩溃通过 stdout 关闭感知（`_wait_for()` 读到空行 → 抛 RuntimeError，附 stderr 内容）。**没有超时机制**——如果子进程不崩也不应答（比如 BPU 卡死），`detect_once` 会永远阻塞在 `PATCHCORE_OK` 上，主循环也随之卡住。这是目前已知的设计缺口。

### 3.5 detect.py：单帧正式检测

`VisionDetector` 是检测期的核心类：

- `load()`：读 bank（特征、threshold、color_threshold、fabric_colors 一起存一起读）→ 建 `ExactNearestIndex` → 启动 BPU 子进程。**检测用的颜色阈值和参考色来自 bank，不是默认值**——保证检测和学习用同一套布面判定。
- `open()`：开摄像头 + 预热 5 帧。
- `detect_once()`：完整一帧流程（见第 1 节数据流向）。布面不足返回 `status="skipped"`（附带 small_image/fabric_mask 供归档用）；正常返回 `normal`；异常返回 `anomaly` 并带上三张图片路径。
- `_save_detection_images()`：异常可视化。patch 分数还原成 23x40 网格 → 放大回 320x180 → 高斯模糊(σ=4) → 按 5/99 分位归一化 → `visible ≥ 0.75` 的区域做形态学闭运算后取轮廓，最大轮廓的 boundingRect 框出可疑区（没有明显连通区域时退回最近邻距离最大的那个 patch 所在格），坐标 ×4 外扩再换算回原图尺寸。产出三张图存 `anomaly_images/待确认/YYYY-MM-DD/`：
  - `*_original.jpg` 摄像头原图（归档用）
  - `*_result.jpg` 三联诊断图 ORIGINAL/HEATMAP/YOLO（给现场人员看）
  - `*_yolo.jpg` 框选图压缩版（≤960 宽、质量 75，**只用于上报**，分类后删除）
- `close()`：释放摄像头 + 结束 BPU 子进程。学习/停机切换都要走这个。

### 3.6 image_archive.py：归档（与算法解耦）

- `save_low_fabric_images()`：布面不足时把小图 + 绿/红区域叠加图拼成二联图，存 `布面太少测试/日期/`。
- `save_anomaly_images(result, archive_dir, category)`：把待确认目录里的原图、三联图 `replace` 移到 `{archive_dir}/{category}/日期/`（`archive_dir` 即 `data/anomaly_images`，`category` 是 `停机` 或 `误报`，由 main.py 按收到的事件给出），重新缩一份 `*_320x180.jpg`，删掉上报用的 yolo 图。

---

## 4. hardware/ —— GPIO 与事件源

`device.py` 全部引脚用 **GPIO.BOARD 物理编号**：

| 设备 | 引脚 | 方向 | 有效信号 |
| --- | ---: | --- | --- |
| 新布学习按钮 | 7 | 输入 | 下降沿 |
| 开始限位继电器 | 3 | 输入 | 下降沿 |
| 停止限位继电器 | 5 | 输入 | 下降沿 |
| 报警/停机继电器 | 15 | 输出 | 高电平 |
| 三色灯红/绿/蓝 | 11/13/19 | 输出 | **低电平点亮**（默认 HIGH） |

`check_all_device(event_queue)` 启动三个 daemon 线程，它们**只往队列放字符串事件**，不做任何业务判断：

1. `start_position_monitor()` → `monitor_position()`：20ms 轮询开始/停止两个继电器，检测 HIGH→LOW 下降沿；`last_position` 去重（同一次行程内不重复触发）。发 `开始限位` / `停止限位`。
2. `monitor_learn_button()`：`GPIO.wait_for_edge(pin7, FALLING, bouncetime=200, timeout=1000)` 循环等待，发 `学习请求`。
3. `monitor_learn_request_file()`：每 0.5s 检查项目根目录的 `learn_request.flag` 文件，存在就删除并当 `学习请求` 处理——**脚本/远程触发学习的通道**，不用到现场按按钮。

`alarm_on()/alarm_off()`、`rgb_red()/rgb_green()/rgb_blue()/rgb_off()` 是主循环可用的输出接口（三色灯当前主要当指示用）。`test_hardware.py` 是独立的现场测试菜单，与生产无关。

---

## 5. rdk_server/ —— 本地服务、状态锁与上报

`server.py` 是 FastAPI 应用，**生产时由 main.py 在同进程后台线程启动**（`start_local_server_in_background()`，会先检查 8001 端口占用并等待 `/api/local/status` 就绪）。配置在 `rdk_server/local_config.json`（总服务端地址、端口、数据路径）。

### 设备身份

- 序列号从 `/proc/device-tree/serial-number` 读（读不到直接报错）。
- 首次启动 POST 总服务端 `/api/device-register`，拿回 `device_code` + `device_token`，存 `rdk_server/data/identity.json`（fcntl 文件锁防并发）。
- token 失效（总服务端 401/403）时 `request_json()` 会用同一序列号自动重新登记并重试一次——**总服务端的 app.db 被删了也不需要手工清理设备端**。

### 本地状态（SQLite：`rdk_server/data/local.db`）

两张表：
- `local_device_state`：一行。`status`（running/defect/stopped）、`defect_locked`、`current_defect`、`pending_command`。
- `defect_samples`：每次异常的记录（名称、图片路径、是否已上报）。

**缺陷锁机制**（`handle_defect_detection()`）：第一次异常 → 存样本 → 上报总服务端 → `defect_locked = 1`。锁定期间再收到的异常只存本地样本（`reported=0`），**不重复上报**。复机命令 → `set_running()` 解锁。

### 上报与命令（两个后台线程，间隔 `poll_seconds` 默认 1s）

- `command_worker()` → `poll_command_once()`：GET 总服务端命令 → `handle_server_command()`：
  - `stop` → 本地置 stopped，往 main.py 队列放 **`停机`**
  - `clear_alarm` / `resume` → 本地置 running，放 **`复机`**
  - 然后向总服务端确认 command-result，清掉本地 pending_command。
- `state_sync_worker()`：启动时把本地状态（含锁定中的最新异常样本 + base64 图片）同步到总服务端 `/api/device-reports`，失败按 1s 重试直到成功——**保证重启后总服务端状态不丢**。

### 接口一览

| 接口 | 调用方 | 作用 |
| --- | --- | --- |
| POST `/api/local/detections` | 视觉主流程（client.py） | 收检测结果；有 defect_name 走缺陷锁逻辑，没有则当作 running 心跳 |
| POST `/api/local/clear-alarm` | 人工联调 | 手动解锁并复机：`set_running()` 后同样调 `notify_main_process("复机")`——**和总服务端 resume 命令走同一条队列，效果完全一致** |
| GET `/api/local/status` | 工具/调试 | 看本地状态 |
| POST `/api/local/poll-command` | 调试 | 手动触发一次命令轮询 |

时间戳统一用 `datetime.now().astimezone().isoformat()`（带时区），总服务端直接还原北京时间，不会误判 UTC。`client.py` 就一个 `report_detection()`：POST 本地 8001，带 defect_name、image_path、detected_at。

---

## 6. 数据与模型目录（谁读谁写）

```text
models/
├── resnet18_180_320_featuremap_accuracy.bin   BPU 模型，只读
├── current_memory_bank.npz     学习生成 ← 检测读取（学习开始时被改名走）
└── previous_memory_bank.npz    上一次学习开始时的 current 改名而来（回退/排查用）

data/
├── normal_training_images/     学习写入（每次学习前清空）← 建库读取
│   └── masks/                  同名 mask，图和 mask 必须成对
├── learning_inspection_images/ 学习写入（trip_XX/，仅人工检查，不建库）
└── anomaly_images/
    ├── 待确认/YYYY-MM-DD/      检测异常先落这里（三张图）
    ├── 停机/YYYY-MM-DD/        真异常归档（原图 + 320x180 + 三联图）
    ├── 误报/YYYY-MM-DD/        复机归档（同上）
    └── 布面太少测试/YYYY-MM-DD/ 布面不足二联图（可注释关闭）
```

注意：`current_memory_bank.npz` 在**发起学习请求的瞬间就被改名成 previous**，学习失败的话 current 是不存在的，检测器启动不了——此时要人工把 previous 改回 current（或重新学习）。`archives/` 是历史手工备份，生产代码不读，部署新机器不要拷。

---

## 7. 部署与调试

### 生产运行

- 入口只有 `main.py`，systemd 服务 `huahong-pipeline.service` 开机自启（实际路径 `/app/huahong/20260601_pipeline/main.py`）。安装/卸载用 `scripts/install_autostart.sh` / `disable_autostart.sh`，详见 `docs/autostart.md`。
- 日志：`sudo journalctl -u huahong-pipeline.service -f`。
- 首次部署要先 `bash vision/build_extractor.sh` 编译 C++ 提取器（改了 cpp 也要重编）。

### 日常联调

`python3 tools/run_tools.py` 菜单：1 相机调试台（`tools/app.py`，浏览器访问 `http://100.92.198.62:8080`，含档位/曝光调整）、2 拍照（`tools/capture_samples.py`）、3 临时 RDK Server、4 上报测试缺陷（用 `docs/imgs/detection.jpg` 模拟）、5 状态检查。**跑主程序前必须退出菜单**——预览/拍照占摄像头，临时 server 占 8001。

### 改代码前的注意事项（坑）

1. **摄像头是独占资源**：检测器、学习采样、预览、拍照四者互斥。main.py 里所有"学习前 stop_detector""停机 close"的写法都是为了释放它，新增并行功能别破坏这个约定。
2. **0.5s 周期是硬约定**：学习和检测同一套计时逻辑。detect_once 单帧耗时如果逼近 0.5s，计时器会自动降频而不是堆积，但整体检测密度会下降。
3. **mask 语义**：255=布面参与评分，None=全布。改 fabric.py 时留意三种边界模式（全布/直线边界/颜色边界）都要保持这个语义。
4. **bank 里存的不止特征**：threshold、color_threshold、fabric_colors 是绑定的一个整体，检测时用的是 bank 里的值。改标定逻辑要考虑新旧 bank 的兼容（npz 里的 `feature_layer`/`input_preprocessing` 字段留作版本标识，但目前 `load()` 并不校验它们）。
5. **事件字符串是模块间协议**：`停机`/`复机`/`学习请求`/`开始限位`/`停止限位` 在 hardware、rdk_server、main 三处出现，改名字要全局搜。
6. **异常图生命周期**：待确认目录是暂存区，靠停机/复机事件归档。如果异常发生但设备一直不停机不复机，图片会一直留在待确认里。
7. **学习请求 flag**：项目根目录放一个 `learn_request.flag` 文件等效于按学习按钮，脚本化触发学习用这个，不用碰 GPIO。
8. `main.py` 里三处标注"不需要时可直接注释"的归档调用（布面不足测试、停机归档、误报归档）是现场可开关项。
