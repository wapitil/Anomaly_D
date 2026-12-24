"""PC 端评估 EfficientAD-S ONNX：ONNX Runtime 三特征推理 + 板端同口径后处理。

在项目根目录运行：
    .venv/bin/python pc/eval_onnx.py data/eval_images
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from task_detection.postprocess import (
    apply_mask,
    is_bright_spot,
    load_constants,
    make_map_from_distances,
    to_score,
)

WIDTH, HEIGHT = 640, 360
DEFAULT_MODEL_DIR = ROOT / "data/model/latest"
DEFAULT_OUT = ROOT / "pc/results/eval"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def make_map(teacher, student, ae, constants):
    channels = teacher.shape[1]
    st = np.mean((teacher - student[:, :channels]) ** 2, axis=1)[0]
    stae = np.mean((ae - student[:, channels:]) ** 2, axis=1)[0]
    return make_map_from_distances(st, stae, constants)


def resolve_artifacts(directory):
    onnx = sorted(directory.glob("model_*.onnx"))
    npz = sorted(directory.glob("postprocess_*.npz"))
    if len(onnx) == 1 and len(npz) == 1:
        return onnx[0], npz[0]
    return directory / "model.onnx", directory / "postprocess.npz"


def main():
    default_model, default_constants = resolve_artifacts(DEFAULT_MODEL_DIR)
    parser = argparse.ArgumentParser(description="Evaluate EfficientAD ONNX on PC (ONNX Runtime).")
    parser.add_argument("image_dir", type=Path, help="directory of images to evaluate")
    parser.add_argument("--model", type=Path, default=default_model)
    parser.add_argument("--constants", type=Path, default=default_constants)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--score-threshold", type=float, default=None,
                        help="override detect.threshold from config/pipeline.json")
    parser.add_argument("--maps", action="store_true", help="save normalized anomaly maps")
    args = parser.parse_args()

    cfg = json.loads((ROOT / "config/pipeline.json").read_text())["detect"]
    threshold = (args.score_threshold if args.score_threshold is not None
                 else float(cfg["threshold"]))
    resize_mode = {"linear": cv2.INTER_LINEAR, "area": cv2.INTER_AREA}[cfg.get("resize", "linear")]
    mask = cfg.get("mask", {})
    bright = cfg.get("bright_spot", {})
    bright_delta = float(bright.get("delta", 0))
    bright_radius = int(bright.get("radius", 5))

    images = sorted(
        path for path in args.image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise SystemExit(f"no images found in {args.image_dir}")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.model), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    constants = load_constants(args.constants)
    args.out.mkdir(parents=True, exist_ok=True)
    maps_dir = args.out / "maps"
    if args.maps:
        maps_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in images:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot read {path}")
        bgr = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=resize_mode)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        teacher, student, ae = session.run(None, {input_name: image})
        anomaly_map = apply_mask(make_map(teacher, student, ae, constants), mask)
        raw_max = float(anomaly_map.max())
        score = to_score(raw_max, constants)
        y, x = np.unravel_index(np.argmax(anomaly_map), anomaly_map.shape)
        bright_hit, diff = is_bright_spot(bgr, (x, y), bright_delta, bright_radius)
        rejected = bool(bright_hit and score > threshold)
        if rejected:
            score = min(score, threshold)
        label = int(score > threshold)
        print(
            f"{path}: raw_max={raw_max:.8f} score={score:.6f} label={label} "
            f"peak=({x},{y}) bright_diff={diff:.1f} rejected={int(rejected)}",
            flush=True,
        )
        if args.maps:
            norm = np.clip((anomaly_map - constants["image_threshold"]) /
                           (constants["pixel_max"] - constants["pixel_min"]) + 0.5, 0, 1)
            cv2.imwrite(str(maps_dir / f"{path.stem}.jpg"),
                        cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO))
        rows.append({
            "file": str(path), "raw_max": raw_max, "score": score, "pred_label": label,
            "peak_x": int(x), "peak_y": int(y),
            "bright_rejected": int(rejected), "bright_diff": round(diff, 1),
        })

    with (args.out / "scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Images: {len(rows)}, anomalies: {sum(r['pred_label'] for r in rows)}, "
          f"threshold: {threshold}")
    print(f"Results: {args.out / 'scores.csv'}")


if __name__ == "__main__":
    main()
