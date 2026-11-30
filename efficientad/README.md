# efficientad/

EfficientAD-S 的训练、导出与验证脚本，全部在 PC 运行。生产运行时只依赖
`deploy/` 与 `task_detection/`，本目录不参与整机流程。板端评估与压测脚本
见 `bench/`（`evaluate_bin.py`、`bench_pipeline.py`，2026-11-30 移入）。

## 文件一览

| 文件 | 作用 | 运行位置 |
|---|---|---|
| `common.py` | 公共库：数据集路径常量、数据视图（symlink）构建、anomalib EfficientAd 模型构建 | PC |
| `train.py` | GPU 训练入口（anomalib Engine，640x360 EfficientAD-S） | PC（GPU） |
| `export_onnx.py` | 从 checkpoint 导出三特征 ONNX（teacher / student / autoencoder），并生成 `postprocess.npz` 后处理常量 | PC |
| `verify_onnx.py` | PC 端验证：ONNX 特征 vs PyTorch 原始模型，误差超容差直接报错退出 | PC |
| `results/` | 训练产物（`EfficientAd/`）、ONNX 与常量（`onnx_features/`）、PC 分析（`efficientad_pc_analysis/`） | — |

已删除（2026-11-30）：`evaluate_pc.py`（PatchCore 时代遗留）、
`dump_features_bin.py` / `compare_features.py`（特征对齐诊断，
结论已固化：板端 BIN 特征与 PC 端 cosine ≥ 0.975，L2 ≤ 1.5e-4）。

## 标准流程（按顺序执行）

```bash
cd efficientad

# 1. 训练（GPU，默认 70000 步，可缩短）
python train.py --max-steps 20000
# 产物: results/EfficientAd/<datamodule>/v*/weights/lightning/model.ckpt

# 2. 导出 ONNX + 后处理常量
python export_onnx.py --checkpoint <ckpt>
# 产物: results/onnx_features/efficientad_s_features.onnx
#       results/onnx_features/postprocess.npz

# 3. PC 端验证导出一致性（可选但建议）
python verify_onnx.py --checkpoint <ckpt>
# 全部误差 < 1e-3 且标签不漂移才算通过

# 4. 转 BIN（hb_mapper，见下方说明）
hb_mapper makertbin --config <mapper.yaml> --model-type onnx

# 5. 把新 BIN 和 postprocess.npz 一起放入 models/
mkdir -p models && cp <new.bin> <new.npz> models/

# 6. 板端评估
python3 bench/evaluate_bin.py \
  models/efficientad_s_features_bayese_640x360_nv12.bin \
  data/eval_images \
  models/postprocess.npz \
  --score-threshold 0.55
```

## hb_mapper 配置说明

仓库里没有保留当时的 mapper yaml（转换是在板端 `/data` 下做的，
日志在 `data/models/hb_mapper_makertbin.log`）。重建模板（以日志为准）：

```yaml
model_parameters:
  onnx_model: "efficientad/results/onnx_features/efficientad_s_features.onnx"
  march: "bayes-e"
  layer_out_dump: false
input_parameters:
  input_name: "rgb"
  input_shape: "1x3x360x640"
  input_type_rt: "nv12"
  input_type_train: "rgb"
  norm_type: "data_scale"
  scale_value: 0.00392156862   # 1/255，与导出脚本 0-1 输入一致
calibration_parameters:
  cal_data_dir: "./cal_data/"   # 正常图 RGB float32 0-1 样本
  cal_data_type: "float32"
```

## 关键约定

- **运行时模型目录是 `models/`**：BIN 与 `postprocess.npz` 放在一起，
  且必须来自同一个 checkpoint，混用则归一化分数全错。
- `efficientad/results/onnx_features/` 只是导出中间产物，运行以 `models/` 为准。
- 训练/导出输入为 RGB float32 [0,1] NCHW 640x360；BIN 运行时输入为
  packed NV12（转换工具自动做 NV12→RGB 归一化）。
- 板端推理用 `hbm_runtime`（RDK OS ≥ 3.5.0 自带），旧 `hobot_dnn` 已弃用。
- 采集到新正常图后重训，产物替换 BIN + npz，阈值
  `config/pipeline.json` 里的 `detect.threshold` 按新分布重新核对。
