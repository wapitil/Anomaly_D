# Models

该目录只保留生产运行和学习回退需要的模型文件。

| 文件 | 用途 |
| --- | --- |
| `resnet18_180_320_featuremap_accuracy.bin` | RDK BPU 特征提取模型，输出 PatchCore 使用的 layer2/layer3 特征 |
| `current_memory_bank.npz` | 当前布匹的正常特征、异常阈值、布面颜色阈值和参考颜色 |
| `previous_memory_bank.npz` | 发起新学习前归档的上一版 bank，用于现场回退和问题排查 |

`main.py` 正式检测读取 `current_memory_bank.npz`。新的学习任务会先把它替换为 `previous_memory_bank.npz`，两趟学习完成后再生成新的 current bank。

不要把离线实验 bank 放回该目录。实验文件会让现场人员无法判断生产程序实际使用哪一版模型。
