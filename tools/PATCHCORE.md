# PatchCore 验证工具

这里仅放人工验证脚本和历史输出。生产检测实现位于 `vision/`，主入口是
`main.py`。工具脚本直接调用生产模块，不维护第二套特征提取或最近邻算法。

## 算法输入

```text
320x180 BGR 图片
  -> RGB、ImageNet mean/std 归一化
  -> BPU ResNet18 layer2/layer3
  -> 3x3 平均池化并融合为 23x40x384
  -> 每张图片 920 个 patch embedding
```

正常库使用完整正常布面图片的全部 patch 作为候选，再用固定随机种子无放回保留
10%。检测时只有 mask 中布面比例至少 95% 的 patch 参与最近邻评分。

## 使用方法

所有命令在项目根目录执行。

编译常驻 BPU 提取器：

```bash
bash vision/build_extractor.sh
```

验证连续推理：

```bash
python3 tools/verify_model.py
```

使用测试图片建立 normal bank：

```bash
python3 tools/build_normal_bank.py
```

检测测试图片并生成分数图：

```bash
python3 tools/check_one_image.py
```

查看 mask 保留的 patch：

```bash
python3 tools/show_mask_patches.py
```

测试 bank 保存在 `tools/model/`，热力图等检查结果保存在 `tools/output/`。
这两个目录都不参与生产运行。
