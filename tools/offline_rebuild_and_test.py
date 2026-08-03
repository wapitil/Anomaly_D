import csv
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vision.bpu import BpuFeatureExtractor
from vision.detect import VisionDetector
from vision.fabric import (
    DEFAULT_FABRIC_POINTS,
    choose_fabric_reference_colors,
    find_fabric_mask,
    make_output_pair,
    sample_fabric_colors,
)
from vision.patchcore import (
    ExactNearestIndex,
    build_normal_bank,
    make_patch_embeddings,
    make_valid_patch_grid,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)


def find_images(directory):
    paths = []
    for suffix in ("*.jpg", "*.jpeg", "*.png"):
        paths.extend(directory.glob(suffix))
    return sorted(paths)


def points_for_image(image):
    height, width = image.shape[:2]
    return tuple(
        (
            round(x * width / 1920),
            round(y * height / 1080),
        )
        for x, y in DEFAULT_FABRIC_POINTS
    )


def segment_image(image, color_threshold, fabric_colors):
    small, fabric_mask, mode, fabric_ratio, _ = find_fabric_mask(
        image,
        points_for_image(image),
        color_threshold,
        detection_size=(320, 180),
        safety_margin=0,
        reference_colors=fabric_colors,
    )
    model_image, model_mask = make_output_pair(small, fabric_mask)
    valid_grid = make_valid_patch_grid(model_mask)
    final_fabric_ratio = cv2.countNonZero(model_mask) / model_mask.size
    return (
        small,
        model_image,
        model_mask,
        valid_grid,
        mode,
        fabric_ratio,
        final_fabric_ratio,
    )


def load_bank(bank_path):
    with np.load(bank_path) as saved:
        features = saved["normal_features"].astype(np.float32)
        threshold = float(saved["threshold"])
        color_threshold = float(saved["color_threshold"])
        fabric_colors = (
            saved["fabric_colors"].astype(np.float32)
            if "fabric_colors" in saved.files
            else None
        )
    return (
        ExactNearestIndex(features),
        threshold,
        color_threshold,
        fabric_colors,
        len(features),
    )


def learn_fabric_colors(source_dir, color_threshold):
    colors = []
    for image_path in sorted(source_dir.glob("trip_*/*.png")):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"历史学习图片读取失败: {image_path}")
        colors.extend(
            sample_fabric_colors(
                image,
                points_for_image(image),
                detection_size=(320, 180),
            )
        )

    reference = choose_fabric_reference_colors(colors, color_threshold)
    print(f"历史布面参考颜色: {reference.round(1).tolist()}", flush=True)
    return reference


# 用历史学习图重新生成当前算法需要的图片和 mask 对。
def prepare_training_images(source_dir, output_dir, color_threshold, fabric_colors):
    image_dir = output_dir / "normal_images"
    mask_dir = image_dir / "masks"
    if image_dir.exists():
        raise RuntimeError(f"离线学习目录已经存在，请先确认旧结果: {image_dir}")

    image_dir.mkdir(parents=True)
    mask_dir.mkdir()
    source_paths = sorted(source_dir.glob("trip_*/*.png"))
    accepted = []

    for source_path in source_paths:
        image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"历史学习图片读取失败: {source_path}")

        small, _, mask, valid_grid, mode, _, final_fabric_ratio = segment_image(
            image,
            color_threshold,
            fabric_colors,
        )
        valid_count = int(valid_grid.sum())
        if final_fabric_ratio < 0.80 or valid_count < 40:
            print(
                f"跳过布面太少的学习图: {source_path} "
                f"fabric={final_fabric_ratio:.1%} patches={valid_count}"
            )
            continue

        name = f"normal_{len(accepted):04d}.png"
        image_path = image_dir / name
        mask_path = mask_dir / name
        if not cv2.imwrite(str(image_path), small):
            raise RuntimeError(f"离线学习图片保存失败: {image_path}")
        if not cv2.imwrite(str(mask_path), mask):
            raise RuntimeError(f"离线学习 mask 保存失败: {mask_path}")
        accepted.append((source_path, mode, valid_count))

    if len(accepted) < 2:
        raise RuntimeError("合格的历史学习图片少于 2 张")

    print(f"历史学习图片准备完成: {len(accepted)}/{len(source_paths)}", flush=True)
    return image_dir, mask_dir


def remember_top(top_rows, item, limit=10):
    top_rows.append(item)
    top_rows.sort(key=lambda row: row["score"], reverse=True)
    del top_rows[limit:]


def save_top_images(top_rows, bank_path, output_dir):
    detector = VisionDetector(bank_path, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for rank, row in enumerate(top_rows, start=1):
        original_path, result_path, yolo_path = detector._save_detection_images(
            row["image"],
            row["valid_grid"],
            row["distances"],
        )
        prefix = (
            f"rank_{rank:02d}_{row['batch']}_{row['path'].stem}"
            f"_score_{row['score']:.4f}"
        )
        original_path.replace(output_dir / f"{prefix}_original.jpg")
        result_path.replace(output_dir / f"{prefix}_result.jpg")
        yolo_path.replace(output_dir / f"{prefix}_yolo.jpg")


# 每张图片只提取一次 BPU 特征，再分别查询当前 bank 和试验 bank。
def test_images(test_dirs, current_bank_path, trial_bank_path, output_dir):
    current_index, current_threshold, color_threshold, _, current_size = load_bank(
        current_bank_path
    )
    trial_index, trial_threshold, _, fabric_colors, trial_size = load_bank(
        trial_bank_path
    )
    print(
        f"当前 bank: memory={current_size} threshold={current_threshold:.6f}\n"
        f"试验 bank: memory={trial_size} threshold={trial_threshold:.6f}",
        flush=True,
    )

    rows = []
    current_top = []
    trial_top = []
    extractor = BpuFeatureExtractor()
    extractor.start()
    try:
        total = sum(len(find_images(directory)) for directory in test_dirs)
        completed = 0
        for test_dir in test_dirs:
            for image_path in find_images(test_dir):
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f"测试图片读取失败: {image_path}")

                (
                    _,
                    model_image,
                    _,
                    valid_grid,
                    mode,
                    fabric_ratio,
                    final_fabric_ratio,
                ) = segment_image(image, color_threshold, fabric_colors)
                valid_count = int(valid_grid.sum())
                completed += 1

                row = {
                    "batch": test_dir.name,
                    "image": image_path.name,
                    "mode": mode,
                    "color_fabric_ratio": f"{fabric_ratio:.6f}",
                    "final_fabric_ratio": f"{final_fabric_ratio:.6f}",
                    "valid_patches": valid_count,
                    "current_score": "",
                    "current_threshold": f"{current_threshold:.6f}",
                    "current_result": "skipped",
                    "trial_score": "",
                    "trial_threshold": f"{trial_threshold:.6f}",
                    "trial_result": "skipped",
                }

                if final_fabric_ratio >= 0.80 and valid_count >= 40:
                    layer2, layer3 = extractor.extract(model_image)
                    patches = make_patch_embeddings(layer2, layer3)
                    queries = patches[valid_grid.reshape(-1)]

                    current_distances, _ = current_index.search(queries)
                    trial_distances, _ = trial_index.search(queries)
                    current_score = float(current_distances.max())
                    trial_score = float(trial_distances.max())
                    row.update(
                        current_score=f"{current_score:.6f}",
                        current_result=(
                            "anomaly" if current_score > current_threshold else "normal"
                        ),
                        trial_score=f"{trial_score:.6f}",
                        trial_result=(
                            "anomaly" if trial_score > trial_threshold else "normal"
                        ),
                    )
                    remember_top(
                        current_top,
                        {
                            "score": current_score,
                            "batch": test_dir.name,
                            "path": image_path,
                            "image": image.copy(),
                            "valid_grid": valid_grid.copy(),
                            "distances": current_distances.copy(),
                        },
                    )
                    remember_top(
                        trial_top,
                        {
                            "score": trial_score,
                            "batch": test_dir.name,
                            "path": image_path,
                            "image": image.copy(),
                            "valid_grid": valid_grid.copy(),
                            "distances": trial_distances.copy(),
                        },
                    )

                rows.append(row)
                if completed % 20 == 0 or completed == total:
                    print(f"离线检测进度: {completed}/{total}", flush=True)
    finally:
        extractor.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    save_top_images(current_top, current_bank_path, output_dir / "current_top10")
    save_top_images(trial_top, trial_bank_path, output_dir / "trial_top10")
    return rows, current_threshold, trial_threshold


def print_summary(rows, current_threshold, trial_threshold):
    print("\n离线检测汇总")
    print(f"当前阈值: {current_threshold:.6f}")
    print(f"试验阈值: {trial_threshold:.6f}")

    batches = sorted({row["batch"] for row in rows})
    for batch in batches + ["全部"]:
        selected = rows if batch == "全部" else [r for r in rows if r["batch"] == batch]
        skipped = sum(row["trial_result"] == "skipped" for row in selected)
        current_anomaly = sum(row["current_result"] == "anomaly" for row in selected)
        trial_anomaly = sum(row["trial_result"] == "anomaly" for row in selected)
        changed_to_normal = sum(
            row["current_result"] == "anomaly" and row["trial_result"] == "normal"
            for row in selected
        )
        changed_to_anomaly = sum(
            row["current_result"] == "normal" and row["trial_result"] == "anomaly"
            for row in selected
        )
        print(
            f"{batch}: images={len(selected)} skipped={skipped} "
            f"current_anomaly={current_anomaly} trial_anomaly={trial_anomaly} "
            f"异常->正常={changed_to_normal} 正常->异常={changed_to_anomaly}"
        )


def main():
    source_dir = PROJECT_ROOT / "data/learning_images"
    work_dir = PROJECT_ROOT / "data/offline_reference_rebuild_20260803"
    current_bank_path = PROJECT_ROOT / "models/current_memory_bank.npz"
    trial_bank_path = PROJECT_ROOT / "models/offline_reference_memory_bank.npz"
    output_dir = PROJECT_ROOT / "tools/output/offline_reference_rebuild_20260803"
    test_dirs = [
        PROJECT_ROOT / "camera/images/20260725_132612",
        PROJECT_ROOT / "camera/images/20260725_135355",
        PROJECT_ROOT / "camera/images/20260725_145859",
    ]

    if trial_bank_path.exists() or output_dir.exists():
        raise RuntimeError("离线试验结果已经存在，请先确认旧结果，避免覆盖")

    _, _, color_threshold, _, _ = load_bank(current_bank_path)
    fabric_colors = learn_fabric_colors(source_dir, color_threshold)
    image_dir, mask_dir = prepare_training_images(
        source_dir,
        work_dir,
        color_threshold,
        fabric_colors,
    )
    build_normal_bank(
        image_dir,
        trial_bank_path,
        mask_dir=mask_dir,
        color_threshold=color_threshold,
        fabric_colors=fabric_colors,
    )
    rows, current_threshold, trial_threshold = test_images(
        test_dirs,
        current_bank_path,
        trial_bank_path,
        output_dir,
    )
    print_summary(rows, current_threshold, trial_threshold)
    print(f"逐图分数: {output_dir / 'scores.csv'}")
    print(f"最高分图片: {output_dir}")


if __name__ == "__main__":
    main()
