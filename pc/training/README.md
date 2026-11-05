# PC 侧训练

## 现在有什么

| 文件 | 用途 |
| --- | --- |
| `hb_feature_extractor.cpp` | BPU 特征提取器的 C++ 实现 |
| `build_extractor.sh` | 编译上面这个提取器，产物输出到 `core/vision/hb_feature_extractor` |

```bash
bash pc/training/build_extractor.sh
```

## 训练入口在哪

训练逻辑本身在 `core/vision/patchcore.py` 的 `build_normal_bank()`，它现在的调用方是板端 `rdk/main.py`：板子跑完学习趟数后，用刚采集的正常样本现场建特征库。

所以严格说，**目前还没有独立的 PC 训练入口**。要在 PC 上离线训练，还需要补一个脚本：

```
读 data/normal_training_images -> build_normal_bank() -> 写 rdk/models/current_memory_bank.npz
```

难点是 `build_normal_bank()` 需要学习阶段算出的布面参考色（`fabric_colors`），PC 侧得先把这个值一起存下来。

## 相关代码

- `core/vision/train.py` — `NormalSampleRecorder`，按出发/到达信号录制正常样本（板端和 PC 连 USB 摄像头都能用）
- `core/vision/patchcore.py` — 特征库构建与异常打分
- `core/vision/bpu.py` — 特征提取，依赖编译好的 `hb_feature_extractor`
