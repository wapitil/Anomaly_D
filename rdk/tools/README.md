# Tools

该模块只保留现场日常联调入口，不参与生产主流程。

```bash
python3 tools/run_tools.py
```

菜单提供：

- 启动或停止摄像头预览；
- 运行独立图片采集；
- 启动或停止临时 RDK Server；
- 模拟一次异常上报；
- 查看相机和本地服务状态。

菜单启动的后台进程会在退出时停止。生产运行 `main.py` 前必须退出该工具，避免摄像头、GPIO 或端口冲突。

已经完成任务的一次性 PatchCore 验证、边界诊断和离线建库脚本已删除。新的临时实验不要长期放在 `tools/`，确认结论后应合入生产模块或删除。

## 相机调试与录制（app.py）

Web 相机工具，一个端口一个页面搞定：抓拍配对、实时预览、1080p 录制、相机体检，外加档位切换和曝光/增益调整。不依赖 `run_tools.py`，单独启动：

```bash
python3 tools/app.py                 # 默认 0.0.0.0:8080
python3 tools/app.py --port 8081     # 或改端口
```

浏览器打开 `http://<工控机IP>:8080`。配置和录制产物都在 `data/camera_tool/`：

```text
data/camera_tool/camera_config.json   前/后相机配对的设备节点
data/camera_tool/videos/*.mp4         录制视频（先写 .avi，结束后自动转封装）
```

采集层在 `camera/stream.py`：预览走 `v4l2-ctl --stream-mmap` 的**原始 MJPG 直通**，
板端不解码也不重编码，浏览器自己解 JPEG。板端实测 1080p 软解一帧要 65ms（cv2 只能到
15fps），直通则稳定 60fps、CPU 接近零——这也是把原来独立的相机预览工具合进调试台的原因。

页面上的"档位"下拉框列的是相机自己声明的 MJPG 档（`--list-formats-ext`）；"曝光与增益"
面板直接读写 V4L2 控制项，改完会重开一次流（UVC 驱动被改控制项会重置视频流）。
采集分辨率/帧率不写死：开流前用 `v4l2-ctl --list-formats-ext` 问相机支持哪些 MJPG 档位，
页面下拉框直接列相机自己声明的档；默认沿用生产口径（优先 1920x1080，帧率上限 30），
要看流畅画面可以在页面上手动切到 60fps 档。现场要压一档就设环境变量：

```bash
CAMERA_FPS=15 python3 tools/app.py
```

依赖系统命令 `v4l2-ctl` 和 `ffmpeg`。**预览、录制、体检都会独占摄像头**，与生产 `main.py`、`run_tools.py` 里的拍照功能不能同时运行。

相机控件统一在 `camera_doctor.DEFAULT_CONTROLS`（只有这一处真源，`app.py` 开流和体检恢复都走它）：

```python
auto_exposure = 1            # 手动曝光
exposure_time_absolute = 20  # 单位 100µs → 2ms
gain = 100
```

固定曝光而不是自动曝光：布面检测要的是"同一批布换个时间拍，像素值也对得上"。
自动曝光会随环境光慢慢漂移，而 normal bank 是学习那套亮度，检测时亮度一变，
patch 特征整体偏移，误报就来了。写入时会先用 `v4l2-ctl --list-ctrls` 读量程，
**超量程的值自动夹住并打 warning**（有些相机曝光上限只有 20ms）。

注意：生产链路的 `vision/train.py` / `main.py` 开相机时**不设这些控制项**，用的是驱动默认值。
要让学习和检测的亮度口径一致，得把同一套参数也加到生产开相机的地方，否则会出现
"学习时一个亮度、检测时另一个亮度"。


代码讲解见 `tools/app_walkthrough.md`。
