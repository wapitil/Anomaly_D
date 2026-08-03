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

正常图片的最终直线 mask 布面占比达到 80% 才参与建库和检测，低于 80% 直接跳过。
图片不区分完整布面或部分布面，
patch 中心位于真实 mask 内就会作为候选，不再向内缩小检测范围，再用固定随机种子
无放回保留 10%。提取特征前，mask 外会生成有限宽度的布面上下文，避免纯黑背景污染
边界特征；生成区域只提供卷积上下文，不参与 PatchCore 评分。
所有图片共用一个 normal bank 和一个异常阈值，检测分数是有效 patch 距离的最大值。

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
