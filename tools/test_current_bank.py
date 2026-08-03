import csv
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vision.detect import VisionDetector
from vision.fabric import find_fabric_mask, make_output_pair
from vision.patchcore import make_patch_embeddings, make_valid_patch_grid


def find_images(directory):
    paths = []
    for suffix in ("*.jpg", "*.jpeg", "*.png"):
        paths.extend(directory.glob(suffix))
    return sorted(paths)


def points_for_image(image, fabric_points):
    height, width = image.shape[:2]
    return tuple(
        (
            round(x * width / 1920),
            round(y * height / 1080),
        )
        for x, y in fabric_points
    )


# 使用当前 bank 检测历史图片，不重新训练或替换 bank。
def test_current_bank(bank_path, image_dirs, output_dir):
    if output_dir.exists():
        raise RuntimeError(f"检测结果目录已经存在，请先确认旧结果: {output_dir}")

    output_dir.mkdir(parents=True)
    anomaly_dir = output_dir / "anomalies"
    detector = VisionDetector(bank_path, anomaly_dir)
    detector.load()

    rows = []
    image_paths = []
    for directory in image_dirs:
        image_paths.extend(find_images(directory))

    try:
        for index, image_path in enumerate(image_paths, start=1):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"检测图片读取失败: {image_path}")

            small, fabric_mask, mode, fabric_ratio, _ = find_fabric_mask(
                image,
                points_for_image(image, detector.fabric_points),
                detector.color_threshold,
                safety_margin=detector.safety_margin,
                reference_colors=detector.fabric_colors,
            )
            model_image, model_mask = make_output_pair(small, fabric_mask)
            valid_grid = make_valid_patch_grid(model_mask)
            valid_count = int(valid_grid.sum())
            final_fabric_ratio = cv2.countNonZero(model_mask) / model_mask.size

            score = None
            status = "skipped"
            original_path = ""
            result_path = ""
            yolo_path = ""

            if (
                final_fabric_ratio >= detector.minimum_fabric_ratio
                and valid_count >= detector.minimum_valid_patches
            ):
                layer2, layer3 = detector.extractor.extract(model_image)
                patches = make_patch_embeddings(layer2, layer3)
                distances, _ = detector.normal_index.search(
                    patches[valid_grid.reshape(-1)]
                )
                score = float(distances.max())
                status = "anomaly" if score > detector.threshold else "normal"

                if status == "anomaly":
                    saved_original, saved_result, saved_yolo = (
                        detector._save_detection_images(
                            image,
                            valid_grid,
                            distances,
                        )
                    )
                    prefix = f"{image_path.parent.name}_{image_path.stem}"
                    original_path = anomaly_dir / f"{prefix}_original.jpg"
                    result_path = anomaly_dir / f"{prefix}_result.jpg"
                    yolo_path = anomaly_dir / f"{prefix}_yolo.jpg"
                    saved_original.replace(original_path)
                    saved_result.replace(result_path)
                    saved_yolo.replace(yolo_path)

            rows.append(
                {
                    "batch": image_path.parent.name,
                    "image": image_path.name,
                    "fabric_mode": mode,
                    "color_fabric_ratio": f"{fabric_ratio:.6f}",
                    "final_fabric_ratio": f"{final_fabric_ratio:.6f}",
                    "valid_patches": valid_count,
                    "score": "" if score is None else f"{score:.6f}",
                    "threshold": f"{detector.threshold:.6f}",
                    "result": status,
                    "original_path": str(original_path),
                    "result_path": str(result_path),
                    "yolo_path": str(yolo_path),
                }
            )

            if index % 20 == 0 or index == len(image_paths):
                print(f"离线异常检测: {index}/{len(image_paths)}", flush=True)
    finally:
        detector.close()

    csv_path = output_dir / "scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    return rows, csv_path


def print_summary(rows, csv_path):
    print("\n当前 bank 离线检测结果")
    for batch in sorted({row["batch"] for row in rows}) + ["全部"]:
        selected = rows if batch == "全部" else [row for row in rows if row["batch"] == batch]
        anomalies = sum(row["result"] == "anomaly" for row in selected)
        skipped = sum(row["result"] == "skipped" for row in selected)
        print(
            f"{batch}: images={len(selected)} anomalies={anomalies} skipped={skipped}"
        )

    ranked = sorted(
        (row for row in rows if row["score"]),
        key=lambda row: float(row["score"]),
        reverse=True,
    )
    print("\n最高分图片")
    for row in ranked[:10]:
        print(
            f"{row['batch']}/{row['image']} score={row['score']} "
            f"result={row['result']} patches={row['valid_patches']}"
        )
    print(f"\n逐图结果: {csv_path}")


def main():
    bank_path = PROJECT_ROOT / "models/current_memory_bank.npz"
    output_dir = PROJECT_ROOT / "tools/output/current_bank_80_percent_20260803"
    image_dirs = [
        PROJECT_ROOT / "camera/images/20260725_132612",
        PROJECT_ROOT / "camera/images/20260725_135355",
        PROJECT_ROOT / "camera/images/20260725_145859",
    ]

    rows, csv_path = test_current_bank(bank_path, image_dirs, output_dir)
    print_summary(rows, csv_path)


if __name__ == "__main__":
    main()
