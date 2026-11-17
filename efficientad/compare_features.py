"""Compare X5 BIN outputs with float ONNX on the same saved NV12 input.

Run: python efficientad/compare_features.py image_dir board_dump_dir
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from anomalib.data.utils import read_image
from torchvision.transforms import v2

from common import IMAGE_SIZE, PROJECT_ROOT
from evaluate_bin import make_map

FEATURE_ONNX = PROJECT_ROOT / "data/efficientad_s_features.onnx"
CONSTANTS = PROJECT_ROOT / "efficientad/results/onnx_features/postprocess.npz"
PC_SUMMARY = PROJECT_ROOT / "efficientad/results/efficientad_pc_analysis/summary.csv"
NAMES = ("teacher", "student", "autoencoder")


def to_nchw(array, layout, shape):
    if array.ndim != 4:
        raise ValueError(f"Expected a 4D buffer, got {array.shape}, layout={layout}")
    layout = layout.upper()
    if layout in ("0", "NHWC", "HB_DNN_LAYOUT_NHWC"):
        if (array.shape[0] != 1 or array.shape[1] < shape[2]
                or array.shape[2] < shape[3] or array.shape[3] < shape[1]):
            raise ValueError(f"Unexpected NHWC buffer {array.shape}, expected {shape}")
        result = array[:, : shape[2], : shape[3], : shape[1]].transpose(0, 3, 1, 2)
        return np.ascontiguousarray(result)
    if layout in ("2", "NCHW", "HB_DNN_LAYOUT_NCHW"):
        if (array.shape[0] != 1 or array.shape[1] < shape[1]
                or array.shape[2] < shape[2] or array.shape[3] < shape[3]):
            raise ValueError(f"Unexpected NCHW buffer {array.shape}, expected {shape}")
        return np.ascontiguousarray(array[:, : shape[1], : shape[2], : shape[3]])
    raise ValueError(f"Unknown layout {layout}, buffer shape {array.shape}, expected {shape}")


def score(anomaly_map, constants):
    return float(np.clip(
        (anomaly_map.max() - constants["image_threshold"])
        / (constants["image_max"] - constants["image_min"]) + 0.5, 0, 1
    ))


def main():
    parser = argparse.ArgumentParser(description="Compare X5 feature dumps with float model")
    parser.add_argument("image_dir", type=Path)
    parser.add_argument("board_dump_dir", type=Path)
    parser.add_argument("--onnx", type=Path, default=FEATURE_ONNX)
    parser.add_argument("--constants", type=Path, default=CONSTANTS)
    parser.add_argument("--pc-summary", type=Path, default=PC_SUMMARY)
    args = parser.parse_args()

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    features = ort.InferenceSession(
        str(args.onnx),
        sess_options=options, providers=["CPUExecutionProvider"],
    )
    with np.load(args.constants) as data:
        constants = {key: float(data[key]) for key in data.files}
    with args.pc_summary.open(newline="") as file:
        pc_scores = {row["file"]: float(row["score"]) for row in csv.DictReader(file)}
    resize = v2.Resize(IMAGE_SIZE, antialias=True)
    dumps = sorted(args.board_dump_dir.rglob("*.npz"))
    if not dumps:
        raise SystemExit(f"No feature dumps found in {args.board_dump_dir}")

    for dump in dumps:
        with np.load(dump) as data:
            image = args.image_dir / str(data["image"])
            nv12 = data["nv12"]
        if not image.is_file():
            raise FileNotFoundError(image)
        height, width = IMAGE_SIZE
        decoded = cv2.cvtColor(nv12.reshape(height * 3 // 2, width), cv2.COLOR_YUV2RGB_NV12)
        pc_input = resize(read_image(image, as_tensor=True)).unsqueeze(0).numpy()
        rgb = decoded.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        input_error = np.abs(rgb - pc_input)
        print(f"{image.name}: decoded NV12 vs PC RGB input max={input_error.max():.6f} mean={input_error.mean():.6f}")
        reference = features.run(list(NAMES), {"rgb": rgb})
        direct_features = features.run(list(NAMES), {"rgb": pc_input})
        with np.load(dump) as data:
            board = [
                to_nchw(
                    data[name], str(data[f"{name}_layout"]),
                    expected.shape,
                )
                for name, expected in zip(NAMES, reference)
            ]

        for name, expected, actual in zip(NAMES, reference, board):
            error = np.abs(expected - actual)
            print(f"  {name} BIN vs float ONNX (same NV12): max={error.max():.6f} mean={error.mean():.6f}")

        float_map = make_map(*reference, constants)
        board_map = make_map(*board, constants)
        direct_map = make_map(*direct_features, constants)
        diff = np.abs(board_map - float_map)
        print(
            f"  raw map BIN vs float ONNX (same NV12): max_error={diff.max():.6f} "
            f"mean_error={diff.mean():.6f}"
        )
        for label, amap in (("BIN", board_map), ("float NV12", float_map), ("float PC input", direct_map)):
            y, x = np.unravel_index(amap.argmax(), amap.shape)
            print(f"  {label}: raw_max={amap.max():.6f} score={score(amap, constants):.6f} peak=({x},{y})")
        if image.name in pc_scores:
            print(f"  PC reference score={pc_scores[image.name]:.6f}")


if __name__ == "__main__":
    main()
