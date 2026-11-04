# AGV 相机调试台（app）代码讲解

> 来源：`/Users/wapiti168/Documents/Pycode/AGV08/tools/`
> 本文讲解 `app.py` 及与它强相关的 `recorder.py`、`camera_doctor.py`、`templates/index.html`。
> **代码已移植到本项目 `tools/`**，本文按原版描述逻辑，移植后的改动见第 7 节。

---

## 1. 它是什么

一个跑在 AGV 车端（Linux 板子）上的 **Web 相机调试台**：浏览器打开 `http://<板子IP>:8080`，就能完成

- 扫描并选择 USB 相机（前/后两路）；
- 抓拍、保存"前/后相机 ↔ 设备节点"配对；
- 实时预览（MJPEG 推流）；
- 录制 1080p 原视频（ffmpeg 直采，不重编码）；
- 一键"相机体检"：帧率上不去时，判断是曝光、USB 链路还是处理循环的问题。

不需要在板子上装 GUI，也不依赖 VNC——**纯 Flask + 浏览器**。

### 文件构成

| 文件 | 作用 |
| --- | --- |
| `app.py` | Flask 应用：相机类、路由、录制控制、页面渲染 |
| `recorder.py` | `Recorder` 类：ffmpeg 直采录制（只搬 MJPG 字节） |
| `camera_doctor.py` | 体检模块：链路/档位/帧率/曝光/开销/并发/时间轴/恢复 8 项检测 |
| `templates/index.html` | 单页前端：设备选择、预览、录制 HUD、日志、体检报告 |

### 目录约定（配置与产物都在项目根，不在 tools 里）

```text
项目根/
├── data/camera_tool/camera_config.json   # 相机配对配置
└── data/camera_tool/videos/              # 录制产物：xxx.avi → 自动转 xxx.mp4
```

`app.py` 里用 `TOOLS_DIR` 的上一级推出 `ROOT_DIR`，所以整包 tools/ 可以直接拷到别的项目结构里，只要保持"tools 的上一级是项目根"。

### 启动

```bash
cd 项目根/tools && python3 app.py     # 监听 0.0.0.0:8080
```

启动日志会**主动列出本机所有 IPv4 地址**（`local_ipv4s()`），因为 Flask 自带横幅只打默认路由那张网卡，AGV 上 PLC 网段和 WiFi 并存时必然漏一个。

---

## 2. app.py 的骨架

### 全局常量

| 常量 | 值 | 说明 |
| --- | --- | --- |
| `PREVIEW_SIZE` | 1280x720 | 预览缩略尺寸上限（相机档位更小时不放大） |
| `PREVIEW_FPS` | 15 | 预览推流帧率 |

分辨率与帧率**不再是常量**：`pick_mode(path)` 现场问相机 `v4l2-ctl --list-formats-ext`，
在 MJPG 档位里优先取 1920x1080，取该分辨率声明的最高帧率（不超过 30）。
理由：相机各不相同，硬写 25fps 时一台只声明 30fps 的相机会被逼去凑一个不存在的档位，
协商反复、帧间隔抖、录出来的文件时长也跟着歪。请求值必须落在相机声明过的档位上。

选档规则在 `camera_doctor.pick_mode()`，`app.py` 和体检共用同一套，
所以"体检说能跑多少"和"录制实际按多少跑"不会打架。现场要临时压一档：
`CAMERA_FPS=15 python3 app.py`。

### Camera 类：一路相机的完整生命周期

- `open(path)`：`pick_mode(path)` 选档 → `cv2.VideoCapture(path, CAP_V4L2)` → 按选定档位设 FOURCC=MJPG / 宽高 / 帧率 → **格式协商之后**才 `reset_and_init_hw()`。顺序不能反：打开设备时 ISP 会重置控制项，先设参数会被冲掉。成功后起 `_loop` 线程，并把档位记在 `self.mode`。
- `_loop()`：持续 `cap.read()`，把整帧存 `self.frame`、把**压缩好的 720p JPEG 缓存在 `self.jpeg_buf`**。预览路由直接取缓存，避免每个 HTTP 连接都重复编码。每 5 秒打一次实测抓帧 fps。
- `snapshot()`：加锁返回当前帧副本（抓拍用）。
- `close()`：置 `running=False` → join 0.6s → `cap.release()`。**任何要独占设备的操作前都必须先调它**。
- `set_v4l2()/get_v4l2()`：`subprocess` 调 `v4l2-ctl` 读写控制项（曝光、增益等）。`get_v4l2()` 用正则从 stdout 里抠出实际生效值。
- `reset_and_init_hw()`：把 `camera_doctor.DEFAULT_CONTROLS` 整份写进设备。**控制项清单只有一份，在 camera_doctor 里**，app 和体检共用同一个来源，改参数只改一处。
- `remux(name)`：录完把 `.avi` 用 `ffmpeg -c copy` 转成 `.mp4` 并删原文件；没有 ffmpeg 就静默跳过。

### 设备枚举与配置

- `scan_devices()`：优先扫 `/dev/v4l/by-path/*video-index0`（**按物理 USB 口固定**，插拔不换号），标签里带 USB 端口号和真实 `videoN`；扫不到才退回 `/dev/video*`。
- `load_cfg()/cam_path(direction)`：配置是 `{"1": 前相机节点, "2": 后相机节点}`，`cam_path()` 把 `front/rear` 映射成 `"1"/"2"`。

### 路由一览

| 路由 | 方法 | 做什么 |
| --- | --- | --- |
| `/` | GET | 渲染页面，带上设备列表、当前配置、规格文字 |
| `/api/pair/capture` | POST | 打开指定设备 → **睡 3 秒等自动测光收敛** → 抓一帧 → base64 返回给前端比对 |
| `/api/pair/save` | POST | 保存前/后相机配对，并**删掉历史遗留的 `front_exp`/`rear_exp`**（旧的曝光缓存不再使用） |
| `/api/stream/start` | POST | 按配对配置打开相机，开始预览 |
| `/api/stream/stop` | POST | 关闭相机，断开预览 |
| `/video_feed` | GET | MJPEG 流：`multipart/x-mixed-replace`，靠 `cam.seq` 变化去重，15fps 推 |
| `/api/record/start` | POST | **先 `cam.close()` 释放设备**（ffmpeg 要独占）→ 起 ffmpeg → 1 秒后补设相机参数 |
| `/api/record/stop` | POST | 停 ffmpeg（等它写完索引）→ `.avi` 转 `.mp4` |
| `/api/doctor` | POST | 先释放相机 → 调 `camera_doctor.run()` 跑 8 项体检 → 返回报告 JSON |

几个容易踩的实现点：

1. **抓拍要等一会儿**：现在是固定曝光（2ms / gain 100），没有 AEC 要收敛，只等 1 秒让首帧编码/ISP 稳定；早期版本用自动曝光时要等 3 秒测光。
2. **录制前必须关预览**：`record_start` 里第一件事就是 `cam.close()`。ffmpeg 和 OpenCV 同时开同一个 `/dev/videoN` 会互相抢。
3. **录制后补设参数**：ffmpeg 打开 V4L2 会重置控制项，`_reapply_controls()` 在后台线程里等 1 秒（等协商完）再把 `DEFAULT_CONTROLS` 写回去，否则录出来的画面参数和预览不一致。
4. **录制中禁止体检**：`/api/doctor` 检查 `rec.running`，直接拒绝——录制时设备被 ffmpeg 独占，体检只会测出一堆"打不开"。

---

## 3. recorder.py：为什么不用 cv2.VideoWriter

核心结论写在模块 docstring 里，值得记住：

> 板端实测 `cv2.VideoWriter` 写一帧 1080p MJPG 要 **284ms（2.6fps）**，同一帧 `cv2.imencode` 只要 45ms——慢在写入路径上。

（`camera_doctor.py` 的注释里同一结论写的是 **275ms**，两处口径略有出入，量级一致，不必纠结具体数字。）

所以录制完全不经过 OpenCV 编码：相机 UVC 输出的本来就是 MJPG，**ffmpeg 用 `-c:v copy` 把 JPEG 流原样封进容器**，CPU 几乎为零，文件时长由驱动时间戳决定。

```text
ffmpeg -y -loglevel error \
  -f v4l2 -input_format mjpeg -video_size <档位宽x高> -framerate <档位帧率> -i /dev/videoN \
  -c:v copy out.avi
```

`Recorder` 的关键设计：

- **`start()` 用 `SETTLE=0.4s` 兜底**：ffmpeg 起不来（设备被占、参数不支持）会立刻退出，等 0.4 秒再 `poll()` 就能抓到，并把 stderr 尾部当错误信息返回——比事后"文件是 0 字节"好排查得多。
- **stderr 落临时文件，不用管道**：管道写满会把 ffmpeg 卡死，而这里只在它退出时才读。
- **`stop()` 发 SIGINT，不发 kill**：ffmpeg 收到 SIGINT 会**写完 AVI 索引**再退出；直接 kill 留下的是打不开的文件。等 4 秒（`STOP_TIMEOUT`）→ SIGTERM 再等 2 秒 → 最后才 kill。返回码 0 / 255（SIGINT）/ -15（SIGTERM）都算正常收尾。
- **参数必须在 `start()` 之前写完**：流跑起来以后再 `v4l2-ctl -c` 改控制项，UVC 驱动会重置视频流，ffmpeg 已排队的 buffer 全部失效，报 `ioctl(VIDIOC_QBUF): Bad file descriptor`，录制直接废掉。原版有个 `_reapply_controls()` 线程专门在开流 1 秒后补参数，就是这个雷，已删除。
- 一次只录一个文件，`start/stop` 不重入，`path` 保留最近一次输出供 `remux()` 用。

---

## 4. camera_doctor.py：体检在查什么

调用方式：`camera_doctor.run(primary, other=None)`，**自己开关设备**，调用方（app）负责先释放。返回：

```python
{
  "device": "/dev/video0",
  "elapsed": 23.4,
  "checks": [ {"key","name","level","lines","..."} , ... ],
  "verdict": ["结论1", "结论2", ...]
}
```

`level` 是 `ok / warn / bad` 三级，前端按级别着色。8 项检测按顺序：

| key | 名称 | 查什么 |
| --- | --- | --- |
| `link` | 设备与链路 | 节点指向、谁在占用（`fuser`）、`lsusb -t` 的 USB 链路（出现 12M/1.5M 全速链路直接判 bad） |
| `fmt` | 能力档位 | `v4l2-ctl --list-formats-ext` 解析出支持的分辨率/帧率档位 |
| `neg` | 格式协商回读 | 打开后实际生效的 FOURCC/尺寸/帧率是否等于请求值 |
| `fps` | 裸读帧率 | 纯 `cap.read()` 采样 3 秒的实测 fps；达标线是"档位 × 90%"，低于"档位 × 75%"报警 |
| `exp` | 曝光与帧率 | **锁 2 秒短曝光做对照**（取帧周期的 40%，30fps 是 13.3ms，15fps 是 26.7ms），看完立刻恢复原值——判断掉帧是不是曝光时间太长导致 |
| `cost` | 处理开销拆解 | 只量**预览链路**：read / resize 到 720p / imencode 各耗时（8 轮），区分"相机给不出"还是"我们处理不完"；刻意不计已下线的 VideoWriter 路径 |
| `conc` | 双相机并发 | 后路单独跑基线 → 两路同时跑，看互相抢 USB 带宽掉多少 |
| `rec` | 录制时间轴 | 录 3 秒，对比**文件内帧率与裸读帧率**（不是和墙钟比），查时间轴是否被拉伸 |
| `restore` | 参数恢复 | 把 `DEFAULT_CONTROLS` 整份写回并复核，证明体检不留状态 |

设计原则（docstring 里写明的）：

- **函数只返回数据，不打印**——展示交给调用方；
- **体检临时改曝光，结束时必须恢复**，`finally` 里恢复原 `auto_exposure` 和 `exposure_time_absolute`；
- `DEFAULT_CONTROLS` 是 app 打开相机时的那套参数，也是恢复目标，**唯一真源**。

---

## 5. templates/index.html：前端做了什么

单文件单页（内联 CSS/JS），无构建步骤。主要交互：

- 设备下拉框（服务端渲染进来的 `devices`）→ 抓拍比对前/后画面 → "保存配对"；
- 预览开关：`<img src="/video_feed">`，靠 MJPEG 流持续刷新；
- 录制开关 + HUD（红点 + `00:00` 计时，前端自己 `setInterval` 计，不轮询后端）；
- 日志面板：所有接口返回的 `msg` 都打到日志里，现场排查主要看它；
- 体检报告：`renderReport()` 把 `checks` 按 ok/warn/bad 渲染成条目 + 结论列表。

两个辅助函数：`postForm()`（`URLSearchParams`，对应后端 `request.form`）、`postJson()`（对应 `request.get_json()`）。页面规格文字由服务端传入，现在写的是"MJPG 自适应档位"——帧率开流时才知道，写死一个数就是骗人。录制目录也由服务端传入，直接显示在页面底部。

---

## 6. 改代码前的注意事项（坑）

1. **设备独占是全局约束**：预览、抓拍、录制、体检四者互斥。顺序永远是"先 `cam.close()` 再用"——`record_start`、`doctor` 都这么写，新增功能照抄这个模式。
2. **参数设置必须在格式协商之后**：`open()` 里先 `cap.set(...)` 再 `reset_and_init_hw()`，反过来会被 ISP 重置。
3. **录制不要改回 `cv2.VideoWriter`**：板端 2.6fps，会直接把需求做废。
4. **停录制用 SIGINT**：`proc.kill()` 会得到损坏的 AVI，`remux` 也救不回来。
5. **`DEFAULT_CONTROLS` 只改一处**：它在 `camera_doctor.py`，app 和体检都引用。分开写两份必然走偏。
6. **配置里的 `front_exp/rear_exp` 已废弃**：`pair_save` 会主动删掉，不要重新引入手动曝光缓存。
7. **网页抓拍只是"看"，不落盘**：`/api/pair/capture` 返回 base64 给前端比对，不写文件；要存图走录制或另加路由。
8. **依赖系统命令**：`v4l2-ctl`（相机控制）、`ffmpeg`（录制/转封装）必须在 PATH 里；缺 ffmpeg 时录制直接返回"直采录制不可用"，但预览/抓拍仍可用。
9. **端口 8080**：与 Anomaly_D 的 8001 本地服务、相机预览 5011 都不是同一个，移植时注意别和现有工具菜单冲突（同机同时跑会抢摄像头，不会抢端口）。

---

## 7. 移植到 Anomaly_D 后的改动

代码现在在 `tools/` 下：`app.py`、`recorder.py`、`camera_doctor.py`、`templates/index.html`。业务逻辑一行没改，只做了四处适配：

| 项 | 原版（AGV08） | 移植后（Anomaly_D） |
| --- | --- | --- |
| 配置目录 | `deploy/camera_config.json` | `data/camera_tool/camera_config.json` |
| 视频目录 | `video/raw/` | `data/camera_tool/videos/` |
| 导入方式 | 仅支持直接运行 | 双模式：`python3 tools/app.py` 和 `python3 -m tools.app` 都能启动 |
| 启动参数 | 端口写死 8080 | `--host/--port`（默认 0.0.0.0:8080，可用 `PORT` 环境变量） |

配套改动：页面标题/品牌从"AGV 相机调试台"改为"相机调试与录制"，页面上的配置路径文案同步；`camera_doctor.py` 里对调用方 `re_app` 的称呼改为 `app.py`。

**移植后要注意的两点**：

1. `camera_doctor.DEFAULT_CONTROLS` 已按本项目改过：`auto_exposure=1`（手动）、`exposure_time_absolute=20`（2ms，实拍扫描验证零过曝）、`gain=100`，其余亮度/色彩项沿用移植来的值。打开相机写一遍，体检结束按同一份恢复，写入前会用 `--list-ctrls` 读量程并把超量程的值夹住（夹了会打 warning）。
2. **生产链路还没同步**：`vision/train.py` 只是 `CAP_PROP_FPS=60`、不碰曝光，`main.py` 也不设控制项。结果是"工具里固定曝光、生产里自动曝光"，学习建库和在线检测的亮度口径可能对不上。要让固定曝光真正生效，得把同一套参数加到生产开相机的地方。
2. 端口与现有工具不冲突（本地服务 8001、`camera/run.sh` 预览 5011），但**摄像头会冲突**：同一时间只能有一个程序占用 `/dev/videoN`。

### 移植后的体验修复

原版有个使用陷阱：**抓拍用下拉框里选中的设备，但预览/录制/体检只读配置文件**。没点"保存配对"时，页面明明选好了设备，预览却报"尚未配置前相机"。

现已改为：`/api/stream/start`、`/api/record/start`、`/api/doctor` 都接受可选的 `path` 表单字段，页面把当前选中的设备直接传过去；只有没传时才回退到 `camera_config.json`。同时抓拍成功后，若该通道设备尚未保存，日志会提示"未保存配对"；`camera_config.json` 仍然只承担**刷新页面后记住上一个选择**的作用。

改完后需要强制刷新页面（模板有改动），再试预览。

### 第二轮：自适应帧率 + 录制中断修复

| 问题 | 原因 | 改法 |
| --- | --- | --- |
| 帧率写死 25 | 相机型号不同，声明的档位不同；请求一个没声明的档位，驱动只能自己凑 | `camera_doctor.pick_mode()` 读 `--list-formats-ext`，优先 1080p 取最高可用档（上限 30），app 和体检共用；判定阈值改成"档位 × 90% / 75%" |
| 录制报 `ioctl(VIDIOC_QBUF): Bad file descriptor`，ffmpeg 最后被 SIGKILL（-9） | `_reapply_controls()` 在 ffmpeg 开流 1 秒后跑 `v4l2-ctl -c`；UVC 驱动会因此重置视频流，ffmpeg 排队的 buffer 全失效 | 删掉该线程，参数改在 `rec.start()` 之前写入；`stop()` 增加 SIGTERM 兜底（4s SIGINT → 2s SIGTERM → kill） |
| 停止录制时偶发"当前没有录制任务" | 前端可能并发发两次 stop，第一次还在等 ffmpeg 收尾，第二次看到 `proc=None` | `Recorder` 加锁，收尾串行化 |
| 不知道视频存哪 | 只打在启动日志里 | 页面底部直接显示目录，停止时的日志/返回值带完整路径 |

录制文件位置：**`data/camera_tool/videos/`**（项目根下）。文件先写成 `.avi`，正常停止后 `Camera.remux()` 用 `ffmpeg -c copy` 转成同名 `.mp4` 并删掉 avi。异常中断时 avi 会留在原地，能打开就手动转一次：

```bash
ffmpeg -i data/camera_tool/videos/front_xxx.avi -c copy data/camera_tool/videos/front_xxx.mp4
```
