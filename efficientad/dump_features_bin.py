"""On X5, dump three BIN feature outputs for comparison with the float ONNX.

Run from the project root on X5:
    python3 efficientad/dump_features_bin.py \
        data/models/efficientad_s_features_bayese_640x360_nv12.bin data/eval_images
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from evaluate_bin import (
    FEATURE_CHANNELS,
    FEATURE_NAMES,
    HEIGHT,
    IMAGE_SUFFIXES,
    RESIZE_MODES,
    WIDTH,
    image_to_nv12,
    read_feature,
)

OUTPUT_DIR = Path("efficientad/output/features")


def main():
    parser = argparse.ArgumentParser(description="Dump X5 BIN feature outputs")
    parser.add_argument("model", type=Path)
    parser.add_argument("image_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--nv12-mode", choices=("original", "i420"), default="original")
    parser.add_argument("--resize-mode", choices=RESIZE_MODES, default="linear")
    args = parser.parse_args()

    from hobot_dnn import pyeasy_dnn as dnn

    model = dnn.load(str(args.model))[0]
    paths = sorted(
        path for path in args.image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise SystemExit(f"No images found in {args.image_dir}")

    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot read {path}")
        bgr = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=RESIZE_MODES[args.resize_mode])
        nv12 = image_to_nv12(bgr, args.nv12_mode)
        outputs = model.forward(nv12)
        if len(outputs) != len(FEATURE_NAMES):
            raise ValueError(f"Expected 3 outputs, got {len(outputs)}")

        arrays = {"image": np.array(str(path.relative_to(args.image_dir))), "nv12": nv12}
        for name, channels, output in zip(FEATURE_NAMES, FEATURE_CHANNELS, outputs):
            data = np.asarray(output.buffer)
            props = output.properties
            layout = str(props.layout)
            read_feature(output, name, channels)
            print(
                f"{path.name} {name}: buffer={data.shape}, dtype={data.dtype}, "
                f"layout={layout}, shape={props.shape}, "
                f"alignedShape={props.alignedShape}, validShape={props.validShape}"
            )
            arrays[name] = data.copy()
            arrays[f"{name}_layout"] = np.array(layout)
            arrays[f"{name}_aligned"] = np.array(props.alignedShape)
            arrays[f"{name}_valid"] = np.array(props.validShape)

        relative = path.relative_to(args.image_dir).with_suffix(".npz")
        target = args.output_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **arrays)
        print(f"Saved {target}")


if __name__ == "__main__":
    main()
