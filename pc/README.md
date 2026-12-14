# pc/

EfficientAD-S 的训练、导出与验证脚本，全部在 PC 运行。生产运行时只依赖
`device/` 与 `task_detection/`，本目录不参与整机流程。板端评估与压测脚本
见 `tools/`（`evaluate_bin.py`、`bench_pipeline.py`）。

## 文件一览

| 文件 | 作用 | 运行位置 |
|---|---|---|
| `common.py` | 旧批次 split 数据视图与模型构建 | PC |
| `run_pipeline.py` | 一次完成：分层抽样 → 训练 → 导出 ONNX/npz → 容器内转 BIN | PC（GPU + Docker） |
| `train.py` | GPU 训练 + 自动导出三特征 ONNX 与 `postprocess.npz`（640x360 EfficientAD-S） | PC（GPU） |
| `eval_onnx.py` | PC 端批量评估：ONNX Runtime 三特征推理 + 板端同口径后处理，输出分数与异常图 | PC |
| `verify_onnx.py` | PC 端验证：ONNX 特征 vs PyTorch 原始模型，误差超容差直接报错退出 | PC |
| `results/` | 训练产物、ONNX 与后处理常量 | — |

已删除（2026-11-30）：`evaluate_pc.py`（PatchCore 时代遗留）、
`dump_features_bin.py` / `compare_features.py`（特征对齐诊断，
结论已固化：板端 BIN 特征与 PC 端 cosine ≥ 0.975，L2 ≤ 1.5e-4）。

## 一次完成流程

确认 `data/normal/` 内的正常布面图后，运行一次即可完成校准集抽样、训练、
ONNX 导出与 BIN 转换：

```bash
cd /home/wapiti/Projects/Anomaly_D
.venv/bin/python pc/run_pipeline.py
```

编排顺序：

1. 按时间分层重建 `data/cal_images/`：带时间戳的图按小时桶等距取 2 张，
   纯数字命名的图按 mtime 日期每批取 5 张。
2. 以训练启动时刻生成运行号 `YYYYMMDD_HHMM`（开发机 CST），调用 `pc/train.py`
   训练并自动导出到 `data/model/<RUN>/`，随后给文件加上同一运行号前缀。
3. 在 OpenExplore 容器内执行 `data/mapper.py`；`--cal-sample-num` 传分层图总数，
   避免默认的 20 张随机抽样破坏分层覆盖。容器按镜像自动发现，未运行时按
   `data/:/data` 挂载新建。
4. 校验三件套齐全，并把 `data/model/latest` 软链指向本次目录：

```text
data/model/<RUN>/model_<RUN>.onnx
data/model/<RUN>/postprocess_<RUN>.npz
data/model/<RUN>/model_<RUN>_bayese_640x360_nv12.bin
```

前两者来自同一次训练，BIN 由该 ONNX 量化得到，三者必须配套。终点到 BIN，
不改动 `models/` 与板端；编排结束会打印两条 `cp` 命令，按
`config/pipeline.json` 的 `model.bin` / `constants` 改名后再部署。
`--container` 可指定已有容器，`--image` 可换 OE 镜像；`--checkpoint` 仅在
训练成功而导出中断时用于重跑导出，正常流程不需要。

训练数据只有 `data/normal/` 里的正常布面图，`data/white_point/` 不参与训练或验证。
数据模块按 `seed=42` 划分：`test_split_ratio=0.2` 划出 20% 作 test，
`val_split_mode="from_test"` 与 `val_split_ratio=0.5` 再从 test 中取一半作 val
（当前 632 张对应 train 506 / val 63 / test 63，全部为正常图）。val 用于计算
分位数与后处理常量，因此这部分留出是必需的。

默认 `5000` 步，约十几分钟；`--max-steps` 可调整。EfficientAD 的学习率调度按
总步数在 95% 处衰减，减少步数是完整但更短的训练，不是中途截断。步数与效果需
用 `pc/eval_onnx.py` 实测后决定，首次运行可能下载 ImageNette 与 teacher 权重。

`train_batch_size` 必须为 1（anomalib 在 `on_train_start` 强制校验，ImageNette
蒸馏 loader 同样固定为 1）。为利用 4080 的 Tensor Core，Engine 使用
`precision="16-mixed"` 且开启 `benchmark=True`；后者要求关闭 `deterministic`，
因此卷积算法选择与数值路径不再完全可复现，但数据划分仍由 `seed=42` 固定。
混合精度保持 fp32 主权重，导出的 ONNX 与 `postprocess.npz` 精度不变。
如需回退，把 `pc/train.py` 中这两行改为 `precision="32"` 并去掉 `benchmark=True`（或改回 `deterministic=True`）。

在 PC 上批量评估（ONNX Runtime，CPU）：

```bash
.venv/bin/python pc/eval_onnx.py data/eval_images --maps
```

默认取 `data/model/latest` 指向的那次产物，可用 `--model` / `--constants`
指定历史某次运行。阈值、mask、亮斑判据默认读 `config/pipeline.json`，与板端同口径；
结果写入 `pc/results/eval/scores.csv`，`--maps` 另存归一化异常图。

## 后续步骤

```bash
# PC 端验证导出一致性（依赖旧 split 数据视图，新流程下需先适配）
.venv/bin/python pc/verify_onnx.py --checkpoint <ckpt>

# 把新 BIN 与 postprocess.npz 一起放入板端 models/，重启服务
# BIN 名需与 config/pipeline.json 的 model.bin 一致
python3 tools/evaluate_bin.py \
  models/1212_model_bayese_640x360_nv12.bin \
  data/eval_images \
  models/postprocess.npz \
  --score-threshold 0.55
```

## hb_mapper 配置说明

转换复用 `data/mapper.py`，由它在工作目录生成 config.yaml 后调用
`hb_mapper makertbin`。关键参数由脚本固定：

- `march: bayes-e`、`input_type_rt: nv12`、`input_type_train: rgb`、
  `norm_type: data_scale`、`scale_value: 0.003921568627451`（1/255）。
- 校准数据由 `data/cal_images/` 转成 RGB float32 NCHW 的 `.rgbchw`。
- 转换日志随 BIN 落到 `data/model/<RUN>/hb_mapper_makertbin.log`。

工作目录 `data/.temporary_workspace_pipeline/` 在转换成功后由 mapper.py 清理。

## 关键约定

- **运行时模型目录是 `models/`**：BIN 与 `postprocess.npz` 放在一起，
  且必须来自同一个 checkpoint，混用则归一化分数全错。
- `data/model/<RUN>/` 是一次完成流程的产物目录，`data/model/latest` 指向最新一次；
  `pc/results/normal_20261212/onnx_features/` 仅用于单独运行 `train.py` 时的默认导出。
  运行以 `models/` 为准。
- 编排产出的 BIN 名为 `model_<RUN>_bayese_640x360_nv12.bin`，部署到 `models/` 时
  需改为 `config/pipeline.json` 里 `model.bin` 指定的名字。
- 训练/导出输入为 RGB float32 [0,1] NCHW 640x360；BIN 运行时输入为
  packed NV12（转换工具自动做 NV12→RGB 归一化）。
- 板端推理用 `hbm_runtime`（RDK OS ≥ 3.5.0 自带），旧 `hobot_dnn` 已弃用。
- 采集到新正常图后重训，产物替换 BIN + npz，阈值
  `config/pipeline.json` 里的 `detect.threshold` 按新分布重新核对。
