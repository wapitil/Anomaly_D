import csv
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vision.bpu import BpuFeatureExtractor
from vision.fabric import (
    clean_mask,
    keep_fabric_area,
    make_color_mask,
    make_output_pair,
    measure_fabric,
    sample_lab_colors,
    scale_fabric_points,
    straighten_edge,
)
from vision.patchcore import (
    PATCH_COLUMNS,
    PATCH_ROWS,
    ExactNearestIndex,
    make_patch_embeddings,
    make_valid_patch_grid,
)


def nearest_distances(queries, normal_features, chunk_size=4096):
    best_squared = np.full(len(queries), np.inf, dtype=np.float32)
    query_squared = np.sum(queries * queries, axis=1)[:, None]

    for start in range(0, len(normal_features), chunk_size):
        chunk = normal_features[start : start + chunk_size]
        chunk_squared = np.sum(chunk * chunk, axis=1)[None, :]
        squared = query_squared + chunk_squared - 2.0 * (queries @ chunk.T)
        best_squared = np.minimum(best_squared, np.maximum(squared, 0.0).min(axis=1))

    return np.sqrt(best_squared)


def reproduce_masks(image, fabric_points, color_threshold, reference_colors):
    small = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
    points = scale_fabric_points(image.shape, fabric_points, (320, 180))
    lab_image = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    current_colors = sample_lab_colors(lab_image, points)

    reference_distances = np.min(
        np.linalg.norm(
            current_colors[:, None, :] - reference_colors[None, :, :],
            axis=2,
        ),
        axis=1,
    )
    anchor = int(np.argmin(reference_distances))
    consistency_limit = max(8.0, color_threshold * 0.75)
    selected = np.linalg.norm(current_colors - current_colors[anchor], axis=1)
    selected = np.flatnonzero(selected <= consistency_limit)
    active_points = [points[index] for index in selected]
    sample_colors = current_colors[selected]

    color_mask = make_color_mask(lab_image, sample_colors, color_threshold)
    color_mask = clean_mask(color_mask)
    color_mask, active_points = keep_fabric_area(color_mask, active_points)
    fabric_ratio, border_ratio = measure_fabric(color_mask)

    if fabric_ratio >= 0.99 and border_ratio >= 0.99:
        straight_mask = np.full(color_mask.shape, 255, dtype=np.uint8)
        mode = "全布"
    else:
        line_points = active_points
        if not line_points:
            yy, xx = np.where(color_mask > 0)
            line_points = [(int(np.median(xx)), int(np.median(yy)))]
        straight_mask = straighten_edge(color_mask, line_points, safety_margin=0)
        if straight_mask is None:
            straight_mask = color_mask.copy()
            mode = "颜色边界"
        else:
            mode = "直线边界"

    return {
        "small": small,
        "points": points,
        "current_colors": current_colors,
        "reference_distances": reference_distances,
        "anchor": anchor,
        "selected": selected,
        "color_mask": color_mask,
        "final_mask": straight_mask,
        "fabric_ratio": fabric_ratio,
        "mode": mode,
    }


def patch_rectangle(patch_index):
    row, column = divmod(patch_index, PATCH_COLUMNS)
    left = round(column * 320 / PATCH_COLUMNS)
    right = round((column + 1) * 320 / PATCH_COLUMNS) - 1
    top = round(row * 180 / PATCH_ROWS)
    bottom = round((row + 1) * 180 / PATCH_ROWS) - 1
    center = ((left + right) // 2, (top + bottom) // 2)
    return row, column, left, top, right, bottom, center


def signed_boundary_distance(mask, point):
    x, y = point
    inside = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    return float(inside[y, x] if mask[y, x] else -outside[y, x])


def save_mask_overlay(image, mask, points, output_path):
    overlay = image.copy()
    green = np.zeros_like(image)
    green[:] = (40, 190, 70)
    overlay[mask > 0] = cv2.addWeighted(
        image[mask > 0],
        0.65,
        green[mask > 0],
        0.35,
        0,
    )
    for index, point in enumerate(points):
        cv2.circle(overlay, point, 4, (30, 30, 245), -1, cv2.LINE_AA)
        cv2.putText(
            overlay,
            str(index),
            (point[0] + 5, point[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    if not cv2.imwrite(str(output_path), overlay):
        raise RuntimeError(f"诊断图片保存失败: {output_path}")


def save_difference(image, color_mask, final_mask, output_path):
    result = image.copy()
    added = (final_mask > 0) & (color_mask == 0)
    removed = (final_mask == 0) & (color_mask > 0)
    result[added] = (30, 30, 245)
    result[removed] = (245, 100, 30)
    if not cv2.imwrite(str(output_path), result):
        raise RuntimeError(f"mask 差异图保存失败: {output_path}")


def save_score_map(image, valid_grid, scores, maximum_patch, output_path):
    grid = np.full((PATCH_ROWS, PATCH_COLUMNS), np.nan, dtype=np.float32)
    grid[valid_grid] = scores
    finite = np.isfinite(grid)
    low = float(np.percentile(grid[finite], 5))
    high = max(float(np.percentile(grid[finite], 99)), low + 1e-6)
    visible = np.nan_to_num((grid - low) / (high - low), nan=0.0)
    visible = np.clip(visible, 0.0, 1.0)
    visible = cv2.resize(visible, (320, 180), interpolation=cv2.INTER_NEAREST)
    heatmap = cv2.applyColorMap((visible * 255).astype(np.uint8), cv2.COLORMAP_JET)
    result = cv2.addWeighted(image, 0.55, heatmap, 0.45, 0)

    _, _, left, top, right, bottom, center = patch_rectangle(maximum_patch)
    cv2.rectangle(result, (left, top), (right, bottom), (255, 255, 255), 2)
    cv2.circle(result, center, 3, (255, 255, 255), -1)
    if not cv2.imwrite(str(output_path), result):
        raise RuntimeError(f"patch 分数图保存失败: {output_path}")


def diagnose_image(image_path, extractor, normal_features, normal_index, bank, output_dir):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"诊断图片读取失败: {image_path}")

    points = tuple(
        (round(x * image.shape[1] / 1920), round(y * image.shape[0] / 1080))
        for x, y in ((480, 540), (960, 540), (1440, 540))
    )
    masks = reproduce_masks(
        image,
        points,
        bank["color_threshold"],
        bank["fabric_colors"],
    )
    model_image, final_mask = make_output_pair(masks["small"], masks["final_mask"])
    valid_grid = make_valid_patch_grid(final_mask)

    layer2, layer3 = extractor.extract(model_image)
    patches = make_patch_embeddings(layer2, layer3)
    valid_indices = np.flatnonzero(valid_grid.reshape(-1))
    queries = patches[valid_indices]
    distances, nearest_indices = normal_index.search(queries)
    maximum_query = int(np.argmax(distances))
    maximum_patch = int(valid_indices[maximum_query])
    nearest = normal_features[nearest_indices[maximum_query]]
    difference = queries[maximum_query] - nearest

    layer2_part = float(np.linalg.norm(difference[:128]))
    layer3_part = float(np.linalg.norm(difference[128:]))
    layer2_scores = nearest_distances(queries[:, :128], normal_features[:, :128])
    layer3_scores = nearest_distances(queries[:, 128:], normal_features[:, 128:])
    layer2_patch = int(valid_indices[int(np.argmax(layer2_scores))])
    layer3_patch = int(valid_indices[int(np.argmax(layer3_scores))])

    row, column, left, top, right, bottom, center = patch_rectangle(maximum_patch)
    cell = masks["small"][top : bottom + 1, left : right + 1]
    dark_ratio = float(np.mean(np.max(cell, axis=2) <= 10))
    added = (final_mask > 0) & (masks["color_mask"] == 0)
    removed = (final_mask == 0) & (masks["color_mask"] > 0)

    name = f"{image_path.parent.name}_{image_path.stem}"
    image_dir = output_dir / name
    image_dir.mkdir(parents=True)
    save_mask_overlay(
        masks["small"],
        masks["color_mask"],
        masks["points"],
        image_dir / "01_color_mask.jpg",
    )
    save_mask_overlay(
        masks["small"],
        final_mask,
        masks["points"],
        image_dir / "02_straight_mask.jpg",
    )
    save_difference(
        masks["small"],
        masks["color_mask"],
        final_mask,
        image_dir / "03_mask_difference.jpg",
    )
    cv2.imwrite(str(image_dir / "04_context.jpg"), model_image)
    save_score_map(
        masks["small"],
        valid_grid,
        distances,
        maximum_patch,
        image_dir / "05_patch_scores.jpg",
    )

    return {
        "batch": image_path.parent.name,
        "image": image_path.name,
        "mode": masks["mode"],
        "fabric_ratio": f"{masks['fabric_ratio']:.6f}",
        "selected_points": ",".join(str(int(value)) for value in masks["selected"]),
        "anchor_point": int(masks["anchor"]),
        "sample_lab": masks["current_colors"].round(1).tolist(),
        "reference_distances": masks["reference_distances"].round(2).tolist(),
        "color_mask_pixels": int(np.count_nonzero(masks["color_mask"])),
        "straight_mask_pixels": int(np.count_nonzero(final_mask)),
        "straight_added_pixels": int(np.count_nonzero(added)),
        "straight_removed_pixels": int(np.count_nonzero(removed)),
        "valid_patches": int(valid_grid.sum()),
        "score": f"{distances[maximum_query]:.6f}",
        "max_patch_row": row,
        "max_patch_column": column,
        "max_patch_center_x": center[0],
        "max_patch_center_y": center[1],
        "max_patch_color_boundary_distance": f"{signed_boundary_distance(masks['color_mask'], center):.3f}",
        "max_patch_dark_pixel_ratio": f"{dark_ratio:.6f}",
        "combined_neighbor_layer2_distance": f"{layer2_part:.6f}",
        "combined_neighbor_layer3_distance": f"{layer3_part:.6f}",
        "layer2_squared_contribution": f"{layer2_part ** 2 / distances[maximum_query] ** 2:.6f}",
        "layer3_squared_contribution": f"{layer3_part ** 2 / distances[maximum_query] ** 2:.6f}",
        "layer2_independent_max": f"{layer2_scores.max():.6f}",
        "layer2_max_patch": str(divmod(layer2_patch, PATCH_COLUMNS)),
        "layer3_independent_max": f"{layer3_scores.max():.6f}",
        "layer3_max_patch": str(divmod(layer3_patch, PATCH_COLUMNS)),
    }


def main():
    bank_path = PROJECT_ROOT / "models/current_memory_bank.npz"
    output_dir = PROJECT_ROOT / "tools/output/border_diagnosis_inward_line_v2_20260803"
    image_paths = [
        PROJECT_ROOT / "camera/images/20260725_132612/0002.jpg",
        PROJECT_ROOT / "camera/images/20260725_132612/0066.jpg",
        PROJECT_ROOT / "camera/images/20260725_132612/0129.jpg",
        PROJECT_ROOT / "camera/images/20260725_135355/0002.jpg",
        PROJECT_ROOT / "camera/images/20260725_135355/0065.jpg",
        PROJECT_ROOT / "camera/images/20260725_145859/0030.jpg",
    ]

    if output_dir.exists():
        raise RuntimeError(f"诊断目录已经存在，请先确认旧结果: {output_dir}")
    output_dir.mkdir(parents=True)

    with np.load(bank_path) as saved:
        normal_features = saved["normal_features"].astype(np.float32)
        bank = {
            "threshold": float(saved["threshold"]),
            "color_threshold": float(saved["color_threshold"]),
            "fabric_colors": saved["fabric_colors"].astype(np.float32),
        }

    normal_index = ExactNearestIndex(normal_features)
    extractor = BpuFeatureExtractor()
    extractor.start()
    try:
        rows = [
            diagnose_image(
                image_path,
                extractor,
                normal_features,
                normal_index,
                bank,
                output_dir,
            )
            for image_path in image_paths
        ]
    finally:
        extractor.close()

    csv_path = output_dir / "diagnosis.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        print(
            row["batch"],
            row["image"],
            f"score={row['score']}",
            f"patch=({row['max_patch_row']},{row['max_patch_column']})",
            f"boundary={row['max_patch_color_boundary_distance']}",
            f"added={row['straight_added_pixels']}",
            f"layer2={row['layer2_squared_contribution']}",
            f"layer3={row['layer3_squared_contribution']}",
        )
    print(f"诊断结果: {output_dir}")


if __name__ == "__main__":
    main()
