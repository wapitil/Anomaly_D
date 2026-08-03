# Huahong Vision Pipeline

主程序负责设备事件、正常样本学习、PatchCore 异常检测和结果上报。

异常上报使用压缩后的 YOLO 检测结果图，在原始画面上框选主要异常区域。

![](docs/imgs/detection.jpg)
## 目录

```text
main.py                 主流程、运行参数和数据路径
vision/                 布面判断、学习、特征提取和异常检测
models/                 BPU 模型和当前 memory bank
data/normal_images/     本次学习拍摄的正常图片
data/defect_images/     检测生成的异常原图、三联诊断图和压缩 YOLO 图
hardware/               GPIO、限位器和报警灯
rdk_server/             本地状态及上报服务
camera/                 相机预览和采集调试工具
tools/                  PatchCore 和服务器验证工具
scripts/                开机自启脚本
docs/                   部署说明
```

## 启动

首次运行或修改 C++ 后先编译：

```bash
bash vision/build_extractor.sh
```

然后启动主程序：

```bash
python3 main.py
```

`main.py` 会在同一进程内启动端口 `8001` 的 RDK Server，并直接接收总服务器下发的
停机和复机命令。生产环境不要再单独运行 `python3 -m rdk_server.server`。

## 检测流程

```text
摄像头画面
  -> 布面 mask
  -> mask 外生成有限宽度的布面上下文，不再涂纯黑
  -> 320x180 模型输入
  -> 常驻 BPU ResNet18 提取 layer2/layer3
  -> PatchCore 920 个局部特征
  -> 与 10% normal memory bank 做最近邻评分
  -> patch 中心位于真实 mask 内才参与评分
  -> 最终布面占比低于 80% 时跳过，不判异常
  -> 正常帧不落盘
  -> 异常帧保存原图和三联诊断图，上传压缩 YOLO 图
```

每次异常会保存同一时间戳的三张图片：`*_original.jpg` 是未经绘制的原始分辨率
相机画面，`*_result.jpg` 横向展示原图、热力图和框选图，`*_yolo.jpg` 是限制宽度并
压缩过的上传图片。网页只上传 YOLO 图，原图和三联图保留在设备本地用于后续训练和
排查误报。

C++ 提取器在检测器启动时加载一次模型，每张图片完成后释放本次 BPU task，停机、
学习或程序退出时才关闭。不要同时从多个线程调用同一个提取器。

## 学习流程

学习请求到达后，主程序释放检测摄像头并清空 `data/normal_images/`。每次开始限位
（BOARD 物理引脚 3）触发后先等待 11 秒，再按 0.5 秒固定周期采图，到停止限位
（BOARD 物理引脚 5）结束，共学习两趟。停止限位回到下一次开始限位的回程不拍照。
学习请求会先把当前 bank 归档为 `models/previous_memory_bank.npz`，确保新布不使用
旧模型。延时结束后先连续取 5 帧，只分析当前光照下的布面 Lab 色差，不保存为正常
样本；使用 5 次结果的中位数作为新阈值，并从多帧采样颜色中学习本批布面的 LAB
参考颜色，从下一帧才开始保存。检测时先用参考颜色找出当前三个采样点中真正落在布面
上的点，再使用该点在当前光照下的颜色分割，背景采样点不会再被定义成布面。
每张画面都做布面判断。最终直线 mask 的布面占比低于 80% 时直接舍弃，不保存为
学习样本；达到 80% 才保存图片及对应 mask。所有合格图片共用
一个 normal bank，不区分完整布面或部分布面；建库时只加入 mask 内缩后的纯布面 patch，
背景不会进入 bank。真实 mask 不向内缩，patch 中心位于布面内就参与建库和检测。
mask 外只生成模型感受野需要的有限上下文：直线边界优先镜像布面，其他区域使用局部
图像修复，生成区域不参与评分。所有候选图片另外保存在 `data/learning_images/` 供检查。

两趟结束后使用这些合格图片建立 `models/current_memory_bank.npz`。所有布面 patch
共同校准一个 PatchCore 异常阈值，图片分数保持为最大有效 patch 距离。bank 同时保存
该异常阈值和本轮自动标定的布面色差阈值。正式检测保持相同取图周期，并对
每张画面执行布面分割，不依赖学习时的帧号或机器位置。新 bank 完整写入前不会覆盖旧 bank。

## 调试工具

常用相机和服务器工具：

```bash
python3 tools/run_tools.py
```

GPIO 按钮、限位器、指示灯和报警输出使用统一硬件测试台：

```bash
python3 -m hardware.test_hardware
```

可以一次测试全部外部输入，也可以从菜单选择单个设备。完整引脚表和操作说明见
`hardware/README.md`。

PatchCore 验证命令见 `tools/PATCHCORE.md`。
