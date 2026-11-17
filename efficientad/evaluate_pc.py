import argparse
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from anomalib.engine import Engine

from common import DATA_VIEW_ROOT, PROJECT_ROOT, build_model


DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "results/efficientad_s_640x360/EfficientAd/batch_one_white_point/latest/weights/lightning/model.ckpt"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "efficientad_pc_analysis"
GROUPS = {
    "normal": DATA_VIEW_ROOT / "test" / "normal",
    "white_point": DATA_VIEW_ROOT / "test" / "white_point",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate EfficientAD-S on all 54 PC test images.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--render-only", action="store_true", help="Redraw existing maps without running inference.")
    return parser.parse_args()


def as_scalar(value) -> float:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return float(np.asarray(value).squeeze())


def save_visualization(
    image_path: Path,
    anomaly_map: np.ndarray,
    score: float,
    pred_label: int,
    true_label: str,
    output_path: Path,
) -> tuple[int, int]:
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(image_path)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    map_y, map_x = np.unravel_index(np.argmax(anomaly_map), anomaly_map.shape)
    image_height, image_width = image_rgb.shape[:2]
    point_x = min(round((map_x + 0.5) * image_width / anomaly_map.shape[1]), image_width - 1)
    point_y = min(round((map_y + 0.5) * image_height / anomaly_map.shape[0]), image_height - 1)

    resized_map = cv2.resize(anomaly_map, (image_width, image_height), interpolation=cv2.INTER_LINEAR)
    map_min = float(resized_map.min())
    map_max = float(resized_map.max())
    normalized_map = (resized_map - map_min) / max(map_max - map_min, 1e-12)

    figure, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)

    axes[0].imshow(image_rgb)
    axes[0].set_title("Original")

    heat = axes[1].imshow(normalized_map, cmap="turbo", vmin=0, vmax=1)
    axes[1].scatter([point_x], [point_y], s=180, facecolors="none", edgecolors="white", linewidths=2)
    axes[1].set_title(f"Anomaly map | raw max={map_max:.6f}")
    figure.colorbar(heat, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(image_rgb)
    axes[2].imshow(normalized_map, cmap="turbo", alpha=0.45, vmin=0, vmax=1)
    axes[2].scatter([point_x], [point_y], s=180, facecolors="none", edgecolors="white", linewidths=2)
    axes[2].set_title("Overlay")

    predicted = "white_point" if pred_label else "normal"
    figure.suptitle(
        f"{image_path.name} | true={true_label} | predicted={predicted} | score={score:.6f}",
        fontsize=14,
    )
    for axis in axes:
        axis.axis("off")

    figure.savefig(output_path, dpi=140)
    plt.close(figure)
    return point_x, point_y


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.csv"

    if args.render_only:
        if not summary_path.is_file():
            raise FileNotFoundError(summary_path)
        with summary_path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        for row in rows:
            true_label = row["true_label"]
            image_path = GROUPS[true_label] / row["file"]
            anomaly_map = np.load(args.output_dir / true_label / "maps" / f"{image_path.stem}.npy")
            save_visualization(
                image_path=image_path,
                anomaly_map=anomaly_map,
                score=float(row["score"]),
                pred_label=int(row["pred_label"]),
                true_label=true_label,
                output_path=args.output_dir / true_label / "visualizations" / image_path.name,
            )
        print(f"Redrawn visualizations: {len(rows)}")
        return

    engine = Engine(default_root_dir=args.output_dir, accelerator="gpu", devices=1)
    model = build_model()
    rows = []

    for true_label, image_dir in GROUPS.items():
        visual_dir = args.output_dir / true_label / "visualizations"
        map_dir = args.output_dir / true_label / "maps"
        visual_dir.mkdir(parents=True, exist_ok=True)
        map_dir.mkdir(parents=True, exist_ok=True)

        predictions = engine.predict(
            model=model,
            data_path=image_dir,
            ckpt_path=args.checkpoint,
            return_predictions=True,
        )

        for batch in predictions:
            for item in batch:
                image_path = Path(item.image_path)
                score = as_scalar(item.pred_score)
                pred_label = int(as_scalar(item.pred_label))
                anomaly_map = item.anomaly_map.detach().cpu().numpy().squeeze()

                np.save(map_dir / f"{image_path.stem}.npy", anomaly_map)
                point_x, point_y = save_visualization(
                    image_path=image_path,
                    anomaly_map=anomaly_map,
                    score=score,
                    pred_label=pred_label,
                    true_label=true_label,
                    output_path=visual_dir / image_path.name,
                )
                rows.append(
                    {
                        "true_label": true_label,
                        "file": image_path.name,
                        "score": score,
                        "pred_label": pred_label,
                        "peak_x": point_x,
                        "peak_y": point_y,
                    }
                )

    with summary_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    normal_false_positives = [row for row in rows if row["true_label"] == "normal" and row["pred_label"] == 1]
    white_point_false_negatives = [
        row for row in rows if row["true_label"] == "white_point" and row["pred_label"] == 0
    ]
    print(f"Images: {len(rows)}")
    print(f"Normal false positives: {len(normal_false_positives)}/11")
    print(f"White-point false negatives: {len(white_point_false_negatives)}/43")
    print("Normal false positives:", [row["file"] for row in normal_false_positives])
    print("White-point false negatives:", [row["file"] for row in white_point_false_negatives])
    print(f"Summary: {summary_path}")
    print(f"Visualizations: {args.output_dir}")


if __name__ == "__main__":
    main()
