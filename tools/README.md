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

移植自 AGV08 项目的 Web 相机工具，提供抓拍配对、实时预览、1080p 录制和相机体检。不依赖 `run_tools.py`，单独启动：

```bash
python3 tools/app.py                 # 默认 0.0.0.0:8080
python3 tools/app.py --port 8081     # 或改端口
```

浏览器打开 `http://<工控机IP>:8080`。配置和录制产物都在 `data/camera_tool/`：

```text
data/camera_tool/camera_config.json   前/后相机配对的设备节点
data/camera_tool/videos/*.mp4         录制视频（先写 .avi，结束后自动转封装）
```

采集分辨率/帧率不写死：开流前用 `v4l2-ctl --list-formats-ext` 问相机支持哪些 MJPG 档位，
优先 1920x1080，取该分辨率声明的最高帧率（上限 30）。现场要压一档就设环境变量：

```bash
CAMERA_FPS=15 python3 tools/app.py
```

依赖系统命令 `v4l2-ctl` 和 `ffmpeg`。**预览、录制、体检都会独占摄像头**，与生产 `main.py`、`camera/01_app.py`、`run_tools.py` 里的拍照功能不能同时运行。

注意：`camera_doctor.DEFAULT_CONTROLS` 是随代码一起移植过来的 AGV 相机参数（brightness/contrast/saturation/gamma 等），打开相机时会写进设备，体检结束也会按这一套恢复。如果布面检测对亮度色彩敏感，先确认这套值适合本现场，或改成自己的基线。

代码讲解见 `tools/app_walkthrough.md`。
