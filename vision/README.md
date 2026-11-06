# Vision

该模块包含生产视觉流程：整帧预处理、提取 BPU 特征、建立 normal bank、执行异常检测和归档图片。

布面分割（颜色阈值 + mask）已删除，历史方案备份在 `backup/fabric_mask/roi.py`。
现在整帧 1920x1080 缩放到 320x180 直接喂模型，毛边和背景靠两趟学习采进
bank 当成正常学掉。

## 文件职责

| 文件 | 用途 | 重点 |
| --- | --- | --- |
| `camera.py` | 打开生产摄像头，开流前固定曝光 | 引用 `common/camera.py` 的曝光参数 |
| `model.py` | 管理常驻 C++ BPU 子进程 + 整帧预处理 | 检测器生命周期内只加载一次模型 |
| `learn.py` | 学习一条链路：采正常样本帧 + 建 normal bank | `Recorder` 采帧，`build_bank` 建库并过滤亮斑脏帧 |
| `detector.py` | 单帧正式检测、异常可视化和图片归档 | 返回 normal 或 anomaly；归档函数也在本文件 |
| `pc/training/hb_feature_extractor.cpp` | RDK BPU 模型加载和特征输出 | 由 Python 通过文件和标准输出协调 |
| `pc/training/build_extractor.sh` | 编译 C++ 提取器 | 首次部署或 C++ 修改后运行 |

## 关键约定

- 模型输入尺寸固定为 `320x180`，整帧缩放，全部 patch 参与评分。
- 整张图的异常分数是所有 patch 最近邻距离的最大值。
- 建库前用 `has_bright_spot` 剔除撞上飞絮/反光亮斑的脏帧。
- 异常图片先进入待确认目录，收到停机或复机后再分类。

该模块通常不单独启动。生产使用 `main.py`；只有调试单帧检测时才直接运行 `python3 -m vision.detector`。
