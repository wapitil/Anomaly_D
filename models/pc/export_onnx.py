import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

from Anomaly_D.models.pc.common import IMAGE_SIZE, PROJECT_ROOT, build_model


DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "pc/results/EfficientAd/batch_one_white_point/v4/weights/lightning/model.ckpt"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "pc/results/onnx_features"
OPSET = 11


class FeatureModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.teacher = model.teacher
        self.student = model.student
        self.ae = model.ae
        self.register_buffer("teacher_mean", model.mean_std["mean"].detach().clone())
        self.register_buffer("teacher_std", model.mean_std["std"].detach().clone())

    def forward(self, image):
        teacher = (self.teacher(image) - self.teacher_mean) / self.teacher_std
        student = self.student(image)
        ae = self.ae(image, IMAGE_SIZE)
        return teacher, student, ae


def main():
    parser = argparse.ArgumentParser(
        description="Export diagnostic EfficientAD-S features (RGB float32, 0-1, NCHW)."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["hyper_parameters"]
    if config["model_size"] != "small" or config["padding"] or not config["pad_maps"]:
        raise ValueError(f"Unexpected EfficientAD architecture: {config}")

    model = build_model()
    model.load_state_dict(checkpoint["state_dict"])
    features = FeatureModel(model.model).eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.output_dir / "efficientad_s_features.onnx"
    torch.onnx.export(
        features,
        torch.zeros(1, 3, *IMAGE_SIZE),
        str(onnx_path),
        input_names=["rgb"],
        output_names=["teacher", "student", "autoencoder"],
        opset_version=OPSET,
        dynamo=False,
    )
    graph = onnx.load(str(onnx_path))
    onnx.checker.check_model(graph)
    if graph.ir_version > 7:
        raise RuntimeError(f"ONNX IR {graph.ir_version} exceeds the X5 toolchain limit")
    ops = Counter(node.op_type for node in graph.graph.node)

    state = checkpoint["state_dict"]
    constants_path = args.output_dir / "postprocess.npz"
    names = ("qa_st", "qb_st", "qa_ae", "qb_ae")
    values = {name: state[f"model.quantiles.{name}"].numpy() for name in names}
    for name in ("image_min", "image_max", "pixel_min", "pixel_max"):
        values[name] = state[f"post_processor.{name}"].numpy()
    values["image_threshold"] = state["post_processor._image_threshold"].numpy()
    np.savez(constants_path, **values)

    print(f"ONNX: {onnx_path}")
    print(f"Postprocess constants: {constants_path}")
    print(f"IR: {graph.ir_version}, opset: {[(item.domain, item.version) for item in graph.opset_import]}")
    print(f"Operators: {dict(sorted(ops.items()))}")
    for item in graph.graph.input:
        print("Input:", item.name, [dim.dim_value for dim in item.type.tensor_type.shape.dim])
    for item in graph.graph.output:
        print("Output:", item.name, [dim.dim_value for dim in item.type.tensor_type.shape.dim])


if __name__ == "__main__":
    main()
