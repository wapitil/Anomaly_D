import argparse
import csv
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from anomalib.data.utils import read_image
from torch.nn import functional as F
from torchvision.transforms import v2

from pc.common import DATA_VIEW_ROOT, IMAGE_SIZE, PROJECT_ROOT, build_model
from pc.train import FeatureModel


DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "pc/results/normal_20261212/EfficientAd/retrain_normal_white_point/v1/weights/lightning/model.ckpt"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "data/model/latest"


DEFAULT_PC = PROJECT_ROOT / "pc/results/efficientad_pc_analysis"
FEATURE_TOLERANCE = 1e-3
MAP_TOLERANCE = 1e-3


def resolve_artifacts(directory):
    onnx = sorted(directory.glob("model_*.onnx"))
    npz = sorted(directory.glob("postprocess_*.npz"))
    if len(onnx) == 1 and len(npz) == 1:
        return onnx[0], npz[0]
    return directory / "model.onnx", directory / "postprocess.npz"


def make_map(teacher, student, ae, constants):
    channels = teacher.shape[1]
    st = ((teacher - student[:, :channels]) ** 2).mean(dim=1, keepdim=True)
    stae = ((ae - student[:, channels:]) ** 2).mean(dim=1, keepdim=True)
    st = F.interpolate(F.pad(st, (4, 4, 4, 4)), size=IMAGE_SIZE, mode="bilinear")
    stae = F.interpolate(F.pad(stae, (4, 4, 4, 4)), size=IMAGE_SIZE, mode="bilinear")
    st = 0.1 * (st - constants["qa_st"]) / (constants["qb_st"] - constants["qa_st"])
    stae = 0.1 * (stae - constants["qa_ae"]) / (constants["qb_ae"] - constants["qa_ae"])
    return 0.5 * (st + stae)


def main():
    parser = argparse.ArgumentParser(description="Compare X5 feature ONNX with PyTorch and PC maps.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pc-dir", type=Path, default=DEFAULT_PC)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this execution environment")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval().to(device)
    features = FeatureModel(model.model).eval().to(device)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    onnx_path, constants_path = resolve_artifacts(args.output_dir)
    session = ort.InferenceSession(str(onnx_path),
                                   sess_options=options, providers=["CPUExecutionProvider"])
    with np.load(constants_path) as data:
        constants = {name: float(data[name]) for name in data.files}
    resize = v2.Resize(IMAGE_SIZE, antialias=True)
    with (args.pc_dir / "summary.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    if args.limit:
        rows = rows[:args.limit]

    feature_error = np.zeros(3)
    torch_map_error = 0.0
    pc_map_error = 0.0
    score_error = 0.0
    label_mismatches = []
    with torch.inference_mode():
        for index, row in enumerate(rows, start=1):
            path = DATA_VIEW_ROOT / "test" / row["true_label"] / row["file"]
            image = resize(read_image(path, as_tensor=True)).unsqueeze(0)
            gpu_image = image.to(device)
            reference = features(gpu_image)
            outputs = session.run(None, {"rgb": image.numpy()})
            feature_error = np.maximum(feature_error, [
                np.max(np.abs(a.cpu().numpy() - b)) for a, b in zip(reference, outputs)
            ])

            teacher, student, ae = (torch.from_numpy(output) for output in outputs)
            raw_map = make_map(teacher, student, ae, constants)
            torch_map_error = max(torch_map_error, (raw_map - model.model(gpu_image).anomaly_map.cpu()).abs().max().item())
            expected = np.load(args.pc_dir / row["true_label"] / "maps" / f"{path.stem}.npy")
            # PC prediction normalizes the map after taking the raw map's maximum as image score.
            normalized = ((raw_map - constants["image_threshold"]) /
                          (constants["pixel_max"] - constants["pixel_min"]) + 0.5).clamp(0, 1)
            pc_map_error = max(pc_map_error, np.max(np.abs(normalized.numpy().squeeze() - expected)))
            raw_score = raw_map.amax().item()
            score = np.clip((raw_score - constants["image_threshold"]) /
                            (constants["image_max"] - constants["image_min"]) + 0.5, 0, 1)
            score_error = max(score_error, abs(score - float(row["score"])))
            if int(score > 0.5) != int(row["pred_label"]):
                label_mismatches.append(row["file"])
            print(f"Verified {index}/{len(rows)}: {row['true_label']}/{row['file']}", flush=True)

    print(f"Images: {len(rows)}")
    print("Max feature errors (teacher, student, autoencoder):", feature_error)
    print(f"Max raw map error vs PyTorch: {torch_map_error:.8g}")
    print(f"Max final map error vs PC: {pc_map_error:.8g}")
    print(f"Max image score error vs PC: {score_error:.8g}")
    print("Label mismatches:", label_mismatches)
    if max(feature_error) > FEATURE_TOLERANCE or max(torch_map_error, pc_map_error, score_error) > MAP_TOLERANCE or label_mismatches:
        raise SystemExit("ONNX verification failed")


if __name__ == "__main__":
    main()
