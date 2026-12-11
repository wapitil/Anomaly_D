"""批量评估 EfficientAD 三输出 BIN，后处理与生产检测同口径。

推理用 hbm_runtime（RDK X5 内置）；后处理复用 task_detection.postprocess，
阈值、mask、亮斑判据、模型/常数路径默认取自 config/pipeline.json。
在项目根目录运行：
    python3 tools/evaluate_bin.py data/eval_images
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import load_config
from task_detection.postprocess import (
    apply_mask,
    is_bright_spot,
    load_constants,
    make_map,
    raw_threshold,
    to_score,
)

WIDTH, HEIGHT = 640, 360
OUTPUT_DIR = Path("tools/output")
MODEL_PATH = Path("models/efficientad_s_features_bayese_640x360_nv12.bin")
IMAGE_DIR = Path("data")
CONSTANTS_PATH = Path("models/postprocess.npz")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
FEATURE_HEIGHT, FEATURE_WIDTH = 82, 152
FEATURE_CHANNELS = (384, 768, 384)
FEATURE_NAMES = ("teacher", "student", "autoencoder")
PAD = 4
RESIZE_MODES = {"linear": cv2.INTER_LINEAR, "area": cv2.INTER_AREA}
HEADER_HEIGHT = 44
HEAT_ALPHA = 0.55


def image_to_nv12(bgr, mode):
    if mode == "i420":
        i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).reshape(-1)
        y_size = WIDTH * HEIGHT
        uv_size = y_size // 4
        u = i420[y_size : y_size + uv_size]
        v = i420[y_size + uv_size :]
        uv = np.empty(uv_size * 2, dtype=np.uint8)
        uv[0::2] = u
        uv[1::2] = v
        return np.concatenate((i420[:y_size], uv))

    # Retain the original conversion to compare against the I420 route.
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV)
    y = yuv[:, :, 0].reshape(-1)
    u = yuv[:, :, 1].reshape(HEIGHT // 2, 2, WIDTH // 2, 2).mean(axis=(1, 3))
    v = yuv[:, :, 2].reshape(HEIGHT // 2, 2, WIDTH // 2, 2).mean(axis=(1, 3))
    uv = np.empty((HEIGHT // 2, WIDTH), dtype=np.uint8)
    uv[:, 0::2] = u.astype(np.uint8)
    uv[:, 1::2] = v.astype(np.uint8)
    return np.concatenate((y, uv.reshape(-1)))


def feature_to_nchw(array, name, channels):
    """Normalize an hbm_runtime output to (1, C, 82, 152); NHWC and aligned padding OK."""
    if array.ndim != 4:
        raise ValueError(f"{name}: expected a 4D output, got {array.shape}")
    if array.dtype not in (np.float16, np.float32, np.float64):
        raise ValueError(
            f"{name}: expected float output, got {array.dtype}; "
            "integer output would need dequantization, check the runtime format"
        )
    if (
        array.shape[1] == channels
        and array.shape[2] >= FEATURE_HEIGHT
        and array.shape[3] >= FEATURE_WIDTH
    ):
        return np.ascontiguousarray(
            array.astype(np.float32)[:, :channels, :FEATURE_HEIGHT, :FEATURE_WIDTH]
        )
    if (
        array.shape[3] == channels
        and array.shape[1] >= FEATURE_HEIGHT
        and array.shape[2] >= FEATURE_WIDTH
    ):
        return np.ascontiguousarray(
            array.astype(np.float32)[:, :FEATURE_HEIGHT, :FEATURE_WIDTH, :channels].transpose(0, 3, 1, 2)
        )
    raise ValueError(f"{name}: unexpected output shape {array.shape}")


def read_feature(output, name, channels):
    """Legacy hobot_dnn output reader (kept for reference; the diagnostic dump scripts were removed)."""
    data = np.asarray(output.buffer)
    layout = str(output.properties.layout).upper()
    if data.dtype != np.float32:
        raise ValueError(f"{name}: expected float32 output, got {data.dtype}")
    if data.ndim != 4:
        raise ValueError(f"{name}: buffer shape={data.shape}, need a 4D buffer")

    if layout in ("0", "NHWC", "HB_DNN_LAYOUT_NHWC"):
        data = data[:, :FEATURE_HEIGHT, :FEATURE_WIDTH, :channels].transpose(0, 3, 1, 2)
    elif layout in ("2", "NCHW", "HB_DNN_LAYOUT_NCHW"):
        data = data[:, :channels, :FEATURE_HEIGHT, :FEATURE_WIDTH]
    else:
        raise ValueError(f"{name}: unknown layout {layout}")
    return np.ascontiguousarray(data)


def load_model(model_path, bpu_cores=None):
    """Load the BIN with hbm_runtime; returns (runtime, model_name, input_name, output_names)."""
    import hbm_runtime

    runtime = hbm_runtime.HB_HBMRuntime(str(model_path))
    model_name = runtime.model_names[0]
    input_name = runtime.input_names[model_name][0]
    output_names = list(runtime.output_names[model_name])
    if bpu_cores:
        try:
            runtime.set_scheduling_params(bpu_cores={model_name: bpu_cores})
            print(f"BPU cores: {bpu_cores}")
        except Exception as exc:
            print(f"BPU cores {bpu_cores} not applied ({exc}); runtime default")
    print(f"model loaded: {model_path} (hbm_runtime, outputs={output_names})")
    return runtime, model_name, input_name, output_names


def forward(meta, nv12, constants):
    runtime, model_name, input_name, output_names = meta
    start = time.perf_counter()
    outputs = runtime.run({model_name: {input_name: nv12}})
    inference_time = time.perf_counter() - start

    result = outputs[model_name]
    features = []
    for index, (name, channels) in enumerate(zip(FEATURE_NAMES, FEATURE_CHANNELS)):
        key = name if name in result else output_names[index]
        features.append(feature_to_nchw(np.asarray(result[key]), name, channels))
    anomaly_map = make_map(*features, constants)
    return anomaly_map, inference_time, time.perf_counter() - start


def save_overlay(bgr, anomaly_map, score, threshold, raw_threshold, out_path):
    overlay = bgr.copy()
    active = anomaly_map > raw_threshold
    if np.any(active):
        peak = float(anomaly_map.max())
        intensity = np.clip(
            (anomaly_map - raw_threshold) / (peak - raw_threshold), 0, 1
        )
        heat = cv2.applyColorMap((intensity * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        blended = cv2.addWeighted(bgr, 1 - HEAT_ALPHA, heat, HEAT_ALPHA, 0)
        overlay[active] = blended[active]
        y, x = np.unravel_index(np.argmax(anomaly_map), anomaly_map.shape)
        cv2.circle(overlay, (int(x), int(y)), 9, (0, 0, 0), 4)
        cv2.circle(overlay, (int(x), int(y)), 9, (255, 255, 255), 2)

    canvas = np.full((HEIGHT + HEADER_HEIGHT, WIDTH * 2, 3), 32, dtype=np.uint8)
    canvas[HEADER_HEIGHT:, :WIDTH] = bgr
    canvas[HEADER_HEIGHT:, WIDTH:] = overlay
    status = "ANOMALY" if score > threshold else "NORMAL"
    color = (75, 90, 240) if score > threshold else (90, 200, 95)
    cv2.putText(canvas, "ORIGINAL", (12, 29), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (240, 240, 240), 2)
    cv2.putText(canvas, f"{status}  score {score:.4f}  threshold {threshold:.2f}",
                (WIDTH + 12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.64, color, 2)
    cv2.imwrite(str(out_path), canvas)


def evaluate(meta, images, image_dir, constants, resize_mode, nv12_mode, threshold,
             mask, bright_delta, bright_radius, output_dir):
    vis_dir = output_dir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)
    rows, times = [], []
    raw_cut = raw_threshold(constants, threshold)

    for path in images:
        prep_start = time.perf_counter()
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot read {path}")
        bgr = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=RESIZE_MODES[resize_mode])
        nv12 = image_to_nv12(bgr, nv12_mode)
        prep_time = time.perf_counter() - prep_start
        anomaly_map, inference_time, elapsed = forward(meta, nv12, constants)
        anomaly_map = apply_mask(anomaly_map, mask)
        raw_max = float(anomaly_map.max())
        score = to_score(raw_max, constants)
        y, x = np.unravel_index(np.argmax(anomaly_map), anomaly_map.shape)
        bright, diff = is_bright_spot(bgr, (x, y), bright_delta, bright_radius)
        rejected = bool(bright and score > threshold)
        if rejected:
            score = min(score, threshold)
        label = int(score > threshold)
        print(
            f"{path}: raw_max={raw_max:.8f} score={score:.6f} "
            f"label={label} peak=({x},{y}) bright_diff={diff:.1f} "
            f"rejected={int(rejected)} "
            f"prep={prep_time * 1000:.1f} ms BIN={inference_time * 1000:.1f} ms "
            f"total={(prep_time + elapsed) * 1000:.1f} ms"
        )
        relative = path.relative_to(image_dir)
        vis_path = vis_dir / relative.parent / f"{relative.stem}_vis.jpg"
        vis_path.parent.mkdir(parents=True, exist_ok=True)
        save_overlay(bgr, anomaly_map, score, threshold, raw_cut, vis_path)
        rows.append({
            "file": str(path), "raw_max": raw_max, "score": score, "pred_label": label,
            "peak_x": x, "peak_y": y,
            "bright_rejected": int(rejected), "bright_diff": round(diff, 1),
            "prep_ms": prep_time * 1000, "bin_ms": inference_time * 1000,
            "total_ms": (prep_time + elapsed) * 1000,
        })
        times.append((prep_time, inference_time, prep_time + elapsed))

    with (output_dir / "results_board.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "file", "raw_max", "score", "pred_label", "peak_x", "peak_y",
            "bright_rejected", "bright_diff", "prep_ms", "bin_ms", "total_ms",
        ])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Results: {output_dir} (resize: {resize_mode}, NV12: {nv12_mode}, threshold: {threshold})")
    print(f"Mean prep latency (read + resize + NV12): {np.mean([t[0] for t in times]) * 1000:.1f} ms")
    print(f"Mean BIN latency: {np.mean([t[1] for t in times]) * 1000:.1f} ms")
    print(f"Mean total latency (excluding visualization and file writes): {np.mean([t[2] for t in times]) * 1000:.1f} ms")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate EfficientAD BIN (production postprocess)")
    parser.add_argument("image_dir", nargs="?", type=Path, default=IMAGE_DIR,
                        help="directory of images to evaluate")
    parser.add_argument("--model", type=Path, default=None,
                        help="BIN path; default: config model.bin")
    parser.add_argument("--constants", type=Path, default=None,
                        help="postprocess.npz; default: config model.constants")
    parser.add_argument("--config", type=Path, default=None,
                        help="pipeline.json; default: config/pipeline.json")
    parser.add_argument("--nv12-mode", choices=("original", "i420"), default=None)
    parser.add_argument("--resize-mode", choices=RESIZE_MODES, default=None)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--score-threshold", type=float, default=None,
                        help="override detect.threshold from config")
    parser.add_argument("--bpu-cores", default="0,1",
                        help="BPU cores for scheduling, comma separated; single core: 0")
    parser.add_argument("--compare", action="store_true",
                        help="Run linear/original and area/i420 on the same images")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg, detect_cfg = cfg["model"], cfg["detect"]
    model_path = args.model or cfg.resolve(model_cfg["bin"])
    constants_path = args.constants or cfg.resolve(model_cfg["constants"])
    threshold = (args.score_threshold if args.score_threshold is not None
                 else float(detect_cfg["threshold"]))
    resize_mode = args.resize_mode or detect_cfg.get("resize", "linear")
    nv12_mode = args.nv12_mode or detect_cfg.get("nv12_mode", "original")
    mask = detect_cfg.get("mask", {})
    bright_cfg = detect_cfg.get("bright_spot", {})
    bright_delta = float(bright_cfg.get("delta", 0))
    bright_radius = int(bright_cfg.get("radius", 5))

    images = sorted(
        path for path in args.image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise SystemExit(f"no images found in {args.image_dir}")

    cores = [int(part) for part in args.bpu_cores.split(",") if part.strip()]
    meta = load_model(model_path, bpu_cores=cores or None)
    constants = load_constants(constants_path)

    if args.compare:
        results = {}
        for name, cmp_resize, cmp_nv12 in (
            ("linear_original", "linear", "original"),
            ("area_i420", "area", "i420"),
        ):
            print(f"\n{name}:")
            results[name] = evaluate(meta, images, args.image_dir, constants, cmp_resize,
                                     cmp_nv12, threshold, mask, bright_delta, bright_radius,
                                     args.output_dir / name)
        print("\nPer-image comparison (candidate - original):")
        for original, candidate in zip(results["linear_original"], results["area_i420"]):
            print(
                f"{original['file']}: score {original['score']:.6f} -> "
                f"{candidate['score']:.6f} (delta {candidate['score'] - original['score']:+.6f}), "
                f"label {original['pred_label']} -> {candidate['pred_label']}, "
                f"total {original['total_ms']:.1f} -> {candidate['total_ms']:.1f} ms"
            )
    else:
        evaluate(meta, images, args.image_dir, constants, resize_mode, nv12_mode,
                 threshold, mask, bright_delta, bright_radius, args.output_dir)


if __name__ == "__main__":
    main()
