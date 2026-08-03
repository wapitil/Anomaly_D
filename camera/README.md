# Camera Viewer

独立摄像头调试页面，用于查看 `/dev/video0` 实时画面并调整 V4L2 参数。

## 启动

```bash
cd /app/huahong/20260601_pipeline
bash camera/run.sh
```

浏览器打开：

```text
http://100.92.198.62:5011
```

## 调参建议

- 先把 `auto_exposure` 改成手动模式，再调 `exposure_time_absolute` 和 `gain`。
- 如果色彩偏差明显，关闭 `white_balance_automatic` 后再调 `white_balance_temperature`。
- `power_line_frequency` 建议在国内照明环境使用 `50 Hz`，可以降低频闪影响。
- 设置后页面会重新读取驱动返回值；如果值没有变化，说明当前驱动拒绝了这个参数或该参数处于 inactive 状态。

## 采集 ONNX 校准图片

`02_cap_images.py` 用来采集后续模型使用的 `320x180` 图片和有效区域 mask。采集时不要同时运行 `01_app.py`，两个程序会抢同一个摄像头。

采集流程和主程序学习流程一致：`START_PIN` 触发后等待 11 秒开始本趟保存，
`STOP_PIN` 触发后完成一趟；从 `STOP_PIN` 回到下一次 `START_PIN` 的回程不拍照。
总图片编号跨趟累计，完成两趟后自动结束。等待
11 秒期间触发 `STOP_PIN` 会取消本趟，不计入完成趟数。默认使用
`START_PIN=3`、`STOP_PIN=5`，引脚采用 `GPIO.BOARD` 物理编号。

1. 停止 Web 预览服务。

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

## 传统颜色分割布面

`03_segment_fabric.py` 是单张图片调试入口，不使用模型。实际处理函数放在
`vision/fabric.py`，通过缩小图、Lab 色差、形态学处理、取样点连通区域和直线
拟合得到布面掩膜；边界可以来自任意方向。

在脚本 `main()` 开头修改输入图片、输出目录、布面取样点和颜色阈值，然后直接运行：

```python
input_path = Path("camera/images/example.jpg")
output_dir = Path("camera/result/fabric_compare")
fabric_points = [(1500, 500)]
color_threshold = 24
```

```bash
cd /app/huahong/20260601_pipeline
python3 camera/03_segment_fabric.py
```

取样点必须落在需要保留的布面内部。脚本保存 `fabric_mask.png`、原图/结果左右排列的 `comparison.jpg`、最终 `320x180` 的 `model_input.jpg` 和 `model_input_mask.png`，不会弹出窗口。边界漏检时增大 `color_threshold`，把非布面带入时减小它；布面颜色受光照影响较大时，可以在 `fabric_points` 中增加取样点。
