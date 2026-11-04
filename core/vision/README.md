# Vision

该模块包含生产视觉流程：识别布面、准备模型输入、提取 BPU 特征、建立 normal bank、执行异常检测和归档图片。

## 文件职责

| 文件 | 用途 | 重点 |
| --- | --- | --- |
| `fabric.py` | 根据颜色和采样点生成布面 mask | 输出 `320x180` 图、真实布面 mask 和边界上下文 |
| `train.py` | 控制两趟学习采集 | 合格图片进入训练集，所有候选图进入检查集 |
| `patchcore.py` | patch 特征整理、最近邻索引和 normal bank 建立 | 只使用 mask 内有效 patch |
| `bpu.py` | 管理常驻 C++ BPU 子进程 | 检测器生命周期内只加载一次模型 |
| `detect.py` | 单帧正式检测和异常可视化 | 返回 normal、skipped 或 anomaly |
| `image_archive.py` | 测试图片和已分类异常图片归档 | 与检测算法分开，可在 `main.py` 注释调用 |
| `hb_feature_extractor.cpp` | RDK BPU 模型加载和特征输出 | 由 Python 通过文件和标准输出协调 |
| `build_extractor.sh` | 编译 C++ 提取器 | 首次部署或 C++ 修改后运行 |

## 关键约定

- 模型输入尺寸固定为 `320x180`。
- mask 的 `255` 表示真实布面，`0` 表示不参与评分的区域。
- 背景可生成有限上下文供卷积感受野使用，但上下文 patch 不参与评分。
- 整张图的异常分数是所有有效 patch 最近邻距离的最大值。
- 布面占比或有效 patch 数不足时返回 `skipped`，不进入 BPU 异常判断。
- 异常图片先进入 `data/anomaly_images/待确认/`，收到停机或复机后再分类。

该模块通常不单独启动。生产使用 `main.py`；只有调试单帧检测时才直接运行 `python3 -m vision.detect`。
