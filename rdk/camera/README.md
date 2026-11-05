# Camera

相机采集层与现场采集脚本。预览界面已并入 `tools/app.py`，这里只留可复用的采集代码和标定数据采集。

## 文件职责

| 文件 | 用途 |
| --- | --- |
| `stream.py` | 采集层：原始 MJPG 直通（`v4l2-ctl --stream-mmap`）、V4L2 控制项读写、相机档位探测 |
| `02_cap_images.py` | 按开始/停止限位采集独立校准数据（320x180 图片 + mask） |

`stream.py` 只被 `tools/app.py` 使用，不被生产 `main.py` 导入。预览、抓拍、录制、体检都会独占摄像头，不能与正式检测同时运行。

## 为什么是原始 MJPG 直通

板端实测：1080p MJPG 软解一帧约 65ms，`cv2.VideoCapture.read()` 只能到 15fps；而预览根本不需要像素——浏览器自己会解 JPEG。`stream.py` 只做字节搬运，板端不解码、不重编码，1080p 可稳定 60fps，CPU 接近零。

buffer 数量固定用 4：实测 `--stream-mmap=4` 稳态 60fps，`=1` 在消费端有 Python 开销时吞吐掉一半到 30fps。buffer 是抗抖动用的，不是提帧率用的；4 个 buffer 意味着最多 4/60≈67ms 的帧延迟，预览无所谓。

## 启动预览

预览已并入调试台，不再单独起服务：

```bash
cd /app/huahong/20260601_pipeline
python3 -m tools.app --port 8080
```

浏览器打开 `http://<工控机IP>:8080`，页面上有档位切换和曝光/增益调整。

## 采集 ONNX 校准图片

`02_cap_images.py` 用来采集后续模型使用的 `320x180` 图片和有效区域 mask。采集时不要同时运行调试台，两个程序会抢同一个摄像头。

采集流程和主程序学习流程一致：`START_PIN` 触发后等待 11 秒开始本趟保存，
`STOP_PIN` 触发后完成一趟；从 `STOP_PIN` 回到下一次 `START_PIN` 的回程不拍照。
总图片编号跨趟累计，完成两趟后自动结束。等待
11 秒期间触发 `STOP_PIN` 会取消本趟，不计入完成趟数。默认使用
`START_PIN=3`、`STOP_PIN=5`，引脚采用 `GPIO.BOARD` 物理编号。

1. 停止调试台（预览会独占摄像头）。

2. 进入项目目录。

```bash
cd /app/huahong/20260601_pipeline
```

3. 相机使用 `1920x1080`，每 0.5 秒保存一张，最终图片和 mask 都等比例缩小为
   `320x180`，不拉伸。JPG 保留缩小后的原始画面，不对布边外区域做镜像或修复填充。
   每一张图片都会判断有效布面并生成 mask，检测出的边界统一向布面内部收缩 2 像素，
   避免保留机器亮边。

```bash
python3 camera/02_cap_images.py --device /dev/video0
```

如果现场安装方向相反，可以在命令中交换开始和停止引脚，不需要修改代码：

```bash
python3 camera/02_cap_images.py --start-pin 3 --stop-pin 5
```

4. 图片默认保存到：

```text
camera/images/年月日_时分秒/
```

每张图片都有一个同名的无损 PNG mask。mask 集中保存在本次目录的 `masks/` 子目录中，`255` 表示有效布面，`0` 表示无效区域。全布图片也会保存一张全 `255` 的 mask，保证图片和 mask 始终一一对应：

```text
0001.jpg
masks/0001.png
```

5. 采集时建议让两趟覆盖真实检测场景，包括不同位置、亮度、背景和目标状态。当前参数
   为等待 11 秒、目标两趟、每 `0.5` 秒保存一张，直接在 `main()` 开头修改即可。
