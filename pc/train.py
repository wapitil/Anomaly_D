import argparse
from collections import Counter

import numpy as np
import onnx
import torch
from torch import nn
from pathlib import Path

from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import EfficientAd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
RESULT_ROOT = PROJECT_ROOT / "pc" / "results" / "normal_20261212"
DEFAULT_OUTPUT = RESULT_ROOT / "onnx_features"
IMAGE_SIZE = (360, 640)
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


def export_onnx(checkpoint_path: Path, output_dir: Path) -> None:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["hyper_parameters"]
    if config["model_size"] != "small" or config["padding"] or not config["pad_maps"]:
        raise ValueError(f"Unexpected EfficientAD architecture: {config}")

    model = EfficientAd(imagenet_dir=DATA_ROOT / "imagenette2", model_size="small", pre_processor=EfficientAd.configure_pre_processor(image_size=IMAGE_SIZE))
    model.load_state_dict(checkpoint["state_dict"])
    features = FeatureModel(model.model).eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "model.onnx"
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
    constants_path = output_dir / "postprocess.npz"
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EfficientAD-S and export ONNX.")
    parser.add_argument("--max-steps", type=int, default=70_000)
    parser.add_argument("--checkpoint", type=Path, help="Export an existing checkpoint without training")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def build_datamodule() -> Folder:
    normal = DATA_ROOT / "normal"
    white_point = DATA_ROOT / "white_point"
    if not any(normal.glob("*.jpg")):
        raise FileNotFoundError(f"No normal JPGs in {normal}")
    if not any(white_point.glob("*.jpg")):
        raise FileNotFoundError(f"No white-point JPGs in {white_point}")

    return Folder(
        name="retrain_normal_white_point",
        root=DATA_ROOT,
        normal_dir="normal",
        abnormal_dir="white_point",
        extensions=(".jpg", ".jpeg"),
        train_batch_size=1,
        eval_batch_size=1,
        num_workers=4,
        test_split_mode="from_dir",
        test_split_ratio=0.2,
        val_split_mode="from_test",
        val_split_ratio=0.5,
        seed=42,
    )


def main() -> None:
    args = parse_args()
    if args.checkpoint is not None:
        export_onnx(args.checkpoint, args.output_dir)
        return
    datamodule = build_datamodule()
    model = EfficientAd(
        imagenet_dir=DATA_ROOT / "imagenette2",
        model_size="small",
        pre_processor=EfficientAd.configure_pre_processor(image_size=IMAGE_SIZE),
    )

    engine = Engine(
        default_root_dir=RESULT_ROOT,
        accelerator="gpu",
        devices=1,
        max_epochs=-1,
        max_steps=args.max_steps,
        deterministic=True,
    )
    engine.fit(model=model, datamodule=datamodule)
    checkpoint_path = engine.best_model_path
    if not checkpoint_path:
        raise RuntimeError("Training finished without a checkpoint; ONNX export was skipped")
    export_onnx(Path(checkpoint_path), args.output_dir)


if __name__ == "__main__":
    main()
