"""Export the trained EfficientAD-S checkpoint to an ONNX for RDK X5 Mapper.

Contract:
    input  images      float32 [1, 3, 360, 640] RGB, in [0, 1]
    output anomaly_map float32 [1, 1, 360, 640], before PC post-processing

Kept outside the graph: PC normalization, score, threshold, drawing.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torchvision.io import read_image

from common import IMAGE_SIZE, PROJECT_ROOT, build_model

ONNX_DIR = PROJECT_ROOT / "efficientad/results/onnx"
PC_DIR = PROJECT_ROOT / "efficientad/results/efficientad_pc_analysis"
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "efficientad/results/EfficientAd/batch_one_white_point/v4/weights/lightning/model.ckpt"
)
DEFAULT_OUTPUT = ONNX_DIR / "efficientad.onnx"
SUMMARY = PC_DIR / "summary.csv"
GROUPS = {
    "normal": PROJECT_ROOT / "data/batch_one/efficientad/test/normal",
    "white_point": PROJECT_ROOT / "data/batch_one/efficientad/test/white_point",
}


class AnomalyMapOnly(nn.Module):
    """Thin wrapper so the exported graph has exactly one output."""

    def __init__(self, efficientad):
        super().__init__()
        self.model = efficientad.model

    def forward(self, images: torch.Tensor):
        output = self.model(images)
        if isinstance(output, dict):
            return output["anomaly_map"]
        return output.anomaly_map


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export EfficientAD-S to X5-friendly ONNX."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--opset", type=int, default=11)
    return parser.parse_args()


def load_model(checkpoint: Path):
    model = build_model()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    model.load_state_dict(state)
    print("[2/6] weights loaded")
    model.eval()
    return model


def pick_images():
    # Use PC scores to select a normal image, a strong anomaly, and a borderline case.
    with SUMMARY.open(newline="") as file:
        rows = list(csv.DictReader(file))

    normal = next(row for row in rows if row["true_label"] == "normal")
    strongest = max(
        (row for row in rows if row["true_label"] == "white_point"),
        key=lambda row: float(row["score"]),
    )
    boundary = min(rows, key=lambda row: abs(float(row["score"]) - 0.55))

    paths = []
    for row in (normal, strongest, boundary):
        path = GROUPS[row["true_label"]] / row["file"]
        if path not in paths:
            paths.append(path)
    print(f"[5/6] reference images: {[p.name for p in paths]}")
    return paths


def prepare(model, image_path):
    image = read_image(str(image_path)).float().div_(255.0).unsqueeze(0)
    return model.pre_processor(image).cpu().numpy()


def main():
    args = parse_args()

    print("[1/6] checking inputs")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not SUMMARY.is_file():
        raise FileNotFoundError(SUMMARY)

    model = load_model(args.checkpoint)
    export_model = AnomalyMapOnly(model).eval()

    print(
        f"[3/6] exporting onnx (opset={args.opset}, 1x3x{IMAGE_SIZE[0]}x{IMAGE_SIZE[1]})"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, 3, IMAGE_SIZE[0], IMAGE_SIZE[1])
    with torch.inference_mode():
        torch.onnx.export(
            export_model,
            example,
            str(args.output),
            input_names=["images"],
            output_names=["anomaly_map"],
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )

    print("[4/6] inspecting graph")
    graph = onnx.load(str(args.output))

    # Record the output shape observed from ONNX Runtime in the graph metadata.
    probe_session = ort.InferenceSession(
        str(args.output), providers=["CPUExecutionProvider"]
    )
    probe = np.zeros((1, 3, *IMAGE_SIZE), dtype=np.float32)
    actual_shape = probe_session.run(["anomaly_map"], {"images": probe})[0].shape
    dims = graph.graph.output[0].type.tensor_type.shape.dim
    if [d.dim_value for d in dims] != list(actual_shape):
        for dim, value in zip(dims, actual_shape):
            dim.ClearField("dim_param")
            dim.dim_value = value
        onnx.save(graph, str(args.output))
        print(f"      pinned output shape: {list(actual_shape)} (was dynamic)")
        graph = onnx.load(str(args.output))

    onnx.checker.check_model(graph)
    opsets = [(item.domain or "ai.onnx", item.version) for item in graph.opset_import]
    print(f"      file      : {args.output}")
    print(f"      ir_version: {graph.ir_version}")
    print(f"      opsets    : {opsets}")
    for kind, items in (("input", graph.graph.input), ("output", graph.graph.output)):
        for item in items:
            dims = [d.dim_value for d in item.type.tensor_type.shape.dim]
            print(f"      {kind:9s} : {item.name} {dims}")
    print(
        f"      operators : {dict(sorted(Counter(n.op_type for n in graph.graph.node).items()))}"
    )
    if graph.ir_version > 7:
        raise RuntimeError(
            f"ir_version={graph.ir_version} > 7, X5 toolchain will reject it; stopping"
        )

    print("[5/6] aligning against PyTorch on real images")
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    for image_path in pick_images():
        data = prepare(model, image_path)
        with torch.inference_mode():
            expected = np.asarray(export_model(torch.from_numpy(data)).detach().cpu())
        actual = session.run(["anomaly_map"], {"images": data})[0]
        if expected.shape != actual.shape:
            raise ValueError(
                f"{image_path.name}: shape mismatch torch={expected.shape} onnx={actual.shape}"
            )

        error = np.abs(expected - actual)
        print(
            f"      {image_path.name}: shape={actual.shape} "
            f"torch_max={expected.max():.6f} onnx_max={actual.max():.6f} "
            f"max_abs_error={error.max():.6e}"
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)

    print("[6/6] done")


if __name__ == "__main__":
    main()
