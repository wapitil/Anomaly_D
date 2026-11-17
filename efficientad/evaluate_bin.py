"""Evaluate the three-output EfficientAD feature BIN on RDK X5.

Run from the project root on X5:
    python3 efficientad/evaluate_bin.py --compare --score-threshold .55
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 640, 360
OUTPUT_DIR = Path("efficientad/output")
MODEL_PATH = Path("data/models/efficientad_s_features_bayese_640x360_nv12.bin")
IMAGE_DIR = Path("data/eval_images")
CONSTANTS_PATH = Path("data/models/postprocess.npz")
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


def read_feature(output, name, channels):
    data = np.asarray(output.buffer)
    props = output.properties
    layout = str(props.layout).upper()
    if data.dtype != np.float32:
        raise ValueError(f"{name}: expected float32 output, got {data.dtype}; check quantization")
    if data.ndim != 4:
        raise ValueError(
            f"{name}: buffer shape={data.shape}, layout={layout}, "
            f"shape={props.shape}, validShape={props.validShape}, "
            f"alignedShape={props.alignedShape}; need a 4D buffer to determine padding"
        )

    if layout in ("0", "NHWC", "HB_DNN_LAYOUT_NHWC"):
        if (data.shape[0] != 1 or data.shape[1] < FEATURE_HEIGHT
                or data.shape[2] < FEATURE_WIDTH or data.shape[3] < channels):
            raise ValueError(f"{name}: unexpected NHWC buffer shape {data.shape}")
        data = data[:, :FEATURE_HEIGHT, :FEATURE_WIDTH, :channels].transpose(0, 3, 1, 2)
    elif layout in ("2", "NCHW", "HB_DNN_LAYOUT_NCHW"):
        if (data.shape[0] != 1 or data.shape[1] < channels
                or data.shape[2] < FEATURE_HEIGHT or data.shape[3] < FEATURE_WIDTH):
            raise ValueError(f"{name}: unexpected NCHW buffer shape {data.shape}")
        data = data[:, :channels, :FEATURE_HEIGHT, :FEATURE_WIDTH]
    else:
        raise ValueError(f"{name}: unknown layout {layout}, buffer shape={data.shape}")
    return np.ascontiguousarray(data)


def make_map(teacher, student, ae, constants):
    channels = teacher.shape[1]
    st = np.mean((teacher - student[:, :channels]) ** 2, axis=1)[0]
    stae = np.mean((ae - student[:, channels:]) ** 2, axis=1)[0]
    st = cv2.resize(np.pad(st, PAD), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    stae = cv2.resize(np.pad(stae, PAD), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    st = 0.1 * (st - constants["qa_st"]) / (constants["qb_st"] - constants["qa_st"])
    stae = 0.1 * (stae - constants["qa_ae"]) / (constants["qb_ae"] - constants["qa_ae"])
    return 0.5 * (st + stae)


def forward(model, nv12, constants):
    start = time.perf_counter()
    outputs = model.forward(nv12)
    inference_time = time.perf_counter() - start
    if len(outputs) != 3:
        raise ValueError(f"Expected three feature outputs, got {len(outputs)}")
    features = [
        read_feature(out, name, channels)
        for out, name, channels in zip(outputs, FEATURE_NAMES, FEATURE_CHANNELS)
    ]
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


def evaluate(model, images, image_dir, constants, resize_mode, nv12_mode, threshold, output_dir):
    vis_dir = output_dir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)
    rows, times = [], []
    raw_threshold = constants["image_threshold"] + (
        threshold - 0.5
    ) * (constants["image_max"] - constants["image_min"])

    for path in images:
        prep_start = time.perf_counter()
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot read {path}")
        bgr = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=RESIZE_MODES[resize_mode])
        nv12 = image_to_nv12(bgr, nv12_mode)
        prep_time = time.perf_counter() - prep_start
        anomaly_map, inference_time, elapsed = forward(model, nv12, constants)
        raw_max = float(anomaly_map.max())
        score = float(np.clip(
            (raw_max - constants["image_threshold"])
            / (constants["image_max"] - constants["image_min"]) + 0.5, 0, 1
        ))
        y, x = np.unravel_index(anomaly_map.argmax(), anomaly_map.shape)
        label = int(score > threshold)
        print(
            f"{path}: raw_min={anomaly_map.min():.8f} "
            f"raw_max={raw_max:.8f} score={score:.6f} "
            f"label={label} peak=({x},{y}) "
            f"prep={prep_time * 1000:.1f} ms BIN={inference_time * 1000:.1f} ms "
            f"total={(prep_time + elapsed) * 1000:.1f} ms"
        )
        relative = path.relative_to(image_dir)
        vis_path = vis_dir / relative.parent / f"{relative.stem}_vis.jpg"
        vis_path.parent.mkdir(parents=True, exist_ok=True)
        save_overlay(bgr, anomaly_map, score, threshold, raw_threshold, vis_path)
        rows.append({
            "file": str(path), "raw_max": raw_max, "score": score, "pred_label": label,
            "prep_ms": prep_time * 1000, "bin_ms": inference_time * 1000,
            "total_ms": (prep_time + elapsed) * 1000,
        })
        times.append((prep_time, inference_time, prep_time + elapsed))

    with (output_dir / "results_board.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "file", "raw_max", "score", "pred_label", "prep_ms", "bin_ms", "total_ms",
        ])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Results: {output_dir} (resize: {resize_mode}, NV12: {nv12_mode}, threshold: {threshold})")
    print(f"Mean prep latency (read + resize + NV12): {np.mean([t[0] for t in times]) * 1000:.1f} ms")
    print(f"Mean BIN latency: {np.mean([t[1] for t in times]) * 1000:.1f} ms")
    print(f"Mean total latency (excluding visualization and file writes): {np.mean([t[2] for t in times]) * 1000:.1f} ms")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate EfficientAD feature BIN")
    parser.add_argument("model", nargs="?", type=Path, default=MODEL_PATH)
    parser.add_argument("image_dir", nargs="?", type=Path, default=IMAGE_DIR)
    parser.add_argument("constants", nargs="?", type=Path, default=CONSTANTS_PATH,
                        help="postprocess.npz from the same checkpoint")
    parser.add_argument("--nv12-mode", choices=("original", "i420"), default="original")
    parser.add_argument("--resize-mode", choices=RESIZE_MODES, default="linear")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--compare", action="store_true", help="Run linear/original and area/i420 on the same images")
    args = parser.parse_args()

    images = sorted(
        path for path in args.image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise SystemExit(f"No images found in {args.image_dir}")

    from hobot_dnn import pyeasy_dnn as dnn

    model = dnn.load(str(args.model))[0]
    with np.load(args.constants) as data:
        constants = {name: float(data[name]) for name in data.files}

    if args.compare:
        results = {}
        for name, resize_mode, nv12_mode in (
            ("linear_original", "linear", "original"),
            ("area_i420", "area", "i420"),
        ):
            print(f"\n{name}:")
            results[name] = evaluate(model, images, args.image_dir, constants, resize_mode,
                                     nv12_mode, args.score_threshold, args.output_dir / name)
        print("\nPer-image comparison (candidate - original):")
        for original, candidate in zip(results["linear_original"], results["area_i420"]):
            print(
                f"{original['file']}: score {original['score']:.6f} -> "
                f"{candidate['score']:.6f} (delta {candidate['score'] - original['score']:+.6f}), "
                f"label {original['pred_label']} -> {candidate['pred_label']}, "
                f"total {original['total_ms']:.1f} -> {candidate['total_ms']:.1f} ms"
            )
    else:
        evaluate(model, images, args.image_dir, constants, args.resize_mode, args.nv12_mode,
                 args.score_threshold, args.output_dir)


if __name__ == "__main__":
    main()
