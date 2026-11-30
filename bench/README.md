# bench/

板端（RDK X5）基准测试与评估脚本。与 `efficientad/`（PC 训练工具链）分离，
本目录只在板端运行，不参与整机生产流程。

## 文件

| 文件 | 作用 |
|---|---|
| `evaluate_bin.py` | 单图/批量评估 BIN 模型（hbm_runtime 直连），输出分数 CSV 与可视化叠加图，用于验证 BIN + `postprocess.npz` 配对、输出 dtype、阈值效果 |
| `bench_pipeline.py` | 流水线吞吐压测：图片目录当帧源，跑与 main.py 完全相同的三段流水线（prep / BPU / post 三线程），不需要相机 |

## 用法（板端项目根目录）

```bash
# 单图评估：验证模型与后处理常量配对
python3 bench/evaluate_bin.py \
  models/efficientad_s_features_bayese_640x360_nv12.bin \
  data/eval_images \
  models/postprocess.npz \
  --score-threshold 0.55

# 流水线吞吐压测（默认读 data/eval_images，30 帧）
python3 bench/bench_pipeline.py --frames 30
python3 bench/bench_pipeline.py <image_dir> --frames 50
```

## 板端实测结果（2026-11-30）

单段耗时（evaluate_bin 串行测量）：prep ≈ 83ms，BIN ≈ 185ms，post ≈ 134ms，
串行合计 ≈ 400ms/帧。

流水线吞吐（bench_pipeline，2 张图循环 30 帧）：首帧 867ms（流水线填充），
稳态平均 **130.3ms/帧 ≈ 7.7 FPS**，优于最慢段（BIN ~185ms）的理论值。
并行时各段独占测量值会因 CPU 争抢变长（prep ~250ms、infer ~230ms），
属正常现象，吞吐不受影响。

结论：软件层面已把 X5 现有模型榨满，吞吐瓶颈在 BIN 推理段（模型地板）。
继续提速只能走模型路线（更小的教师/学生变体、降低模型计算量）。

输出目录：`bench/output/`（evaluate_bin 的叠加图与 CSV）。
