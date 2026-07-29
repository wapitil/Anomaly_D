import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vision.bpu import IMAGE_HEIGHT, IMAGE_WIDTH, BpuFeatureExtractor
from vision.patchcore import (
    PATCH_COLUMNS,
    PATCH_ROWS,
    ExactNearestIndex,
    make_patch_embeddings,
    make_valid_patch_grid,
)


def load_normal_bank(bank_path):
    bank_path = Path(bank_path)
    if not bank_path.is_file():
        raise RuntimeError(f"没有找到 PatchCore memory bank: {bank_path}")

    with np.load(bank_path) as saved:
        normal_features = saved["normal_features"].astype(np.float32)
        threshold = float(saved["threshold"])
        feature_layer = str(saved["feature_layer"])

    if feature_layer != "patchcore_layer2_layer3":
        raise RuntimeError(f"memory bank 不是当前 PatchCore 格式: {feature_layer}")
    if normal_features.ndim != 2 or normal_features.shape[1] != 384:
        raise RuntimeError(f"memory bank shape 不对: {normal_features.shape}")

    return normal_features, threshold


def make_score_grid(valid_grid, valid_scores):
    score_grid = np.full((PATCH_ROWS, PATCH_COLUMNS), np.nan, dtype=np.float32)
    score_grid[valid_grid] = valid_scores
    return score_grid


# PatchCore 把 patch score 放大到原图，再用 sigma=4 做高斯平滑。
def make_anomaly_map(score_grid, valid_grid):
    filled_scores = np.nan_to_num(score_grid, nan=0.0)
    anomaly_map = cv2.resize(
        filled_scores,
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )
    anomaly_map = cv2.GaussianBlur(anomaly_map, (0, 0), sigmaX=4, sigmaY=4)

    valid_pixels = cv2.resize(
        valid_grid.astype(np.uint8),
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    anomaly_map[~valid_pixels] = np.nan
    return anomaly_map


def find_main_red_region(anomaly_map):
    valid_scores = anomaly_map[np.isfinite(anomaly_map)]
    display_low = float(np.percentile(valid_scores, 5))
    display_high = max(float(np.percentile(valid_scores, 99)), display_low + 1e-6)
    visible = (anomaly_map - display_low) / (display_high - display_low)

    # JET 热力图从约 75% 开始进入红色段，只保留这一段。
    red_mask = np.zeros(anomaly_map.shape, dtype=np.uint8)
    red_mask[np.isfinite(anomaly_map) & (visible >= 0.75)] = 255
    kernel = np.ones((5, 5), dtype=np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        red_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    contours = [contour for contour in contours if cv2.contourArea(contour) >= 12]
    if not contours:
        return None

    main_contour = max(contours, key=cv2.contourArea)
    x, y, width, height = cv2.boundingRect(main_contour)
    return x, y, x + width - 1, y + height - 1


def make_heatmap_image(image, anomaly_map):
    valid_pixels = np.isfinite(anomaly_map)
    valid_scores = anomaly_map[valid_pixels]
    display_low = float(np.percentile(valid_scores, 5))
    display_high = max(float(np.percentile(valid_scores, 99)), display_low + 1e-6)
    visible = np.nan_to_num(anomaly_map, nan=display_low)
    visible = np.clip(
        (visible - display_low) / (display_high - display_low),
        0.0,
        1.0,
    )
    heatmap = cv2.applyColorMap((visible * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colored = cv2.addWeighted(image, 0.55, heatmap, 0.45, 0)
    result = image.copy()
    result[valid_pixels] = colored[valid_pixels]
    return result


def draw_detection_result(image, box):
    result = image.copy()
    if box is None:
        return result

    left, top, right, bottom = box
    left = max(0, left - 4)
    top = max(0, top - 4)
    right = min(IMAGE_WIDTH - 1, right + 4)
    bottom = min(IMAGE_HEIGHT - 1, bottom + 4)

    fill = result.copy()
    cv2.rectangle(fill, (left, top), (right, bottom), (35, 65, 245), -1)
    cv2.addWeighted(fill, 0.08, result, 0.92, 0, result)
    cv2.rectangle(
        result,
        (left, top),
        (right, bottom),
        (35, 65, 245),
        2,
        cv2.LINE_AA,
    )
    return result


def main():
    bank_path = PROJECT_ROOT / "models/patchcore_memory_bank.npz"

    test_dir = PROJECT_ROOT / "camera/images/20260725_132612"
    image_path = test_dir / "0129.jpg"
    mask_path = test_dir / "masks/0004.png"

    current_dir = Path(__file__).resolve().parents[0]
    output_dir = current_dir / "output/check_0129"

    normal_features, threshold = load_normal_bank(bank_path)

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise RuntimeError("测试图片或 mask 读取失败")
    valid_grid = make_valid_patch_grid(mask)

    extractor = BpuFeatureExtractor()
    extractor.start()
    try:
        layer2, layer3 = extractor.extract(image)
    finally:
        extractor.close()
    all_patches = make_patch_embeddings(layer2, layer3)

    query_features = all_patches[valid_grid.reshape(-1)]
    valid_scores, _ = ExactNearestIndex(normal_features).search(query_features)
    image_score = float(valid_scores.max())

    print(f"测试图片: {image_path}")
    print(f"使用 mask: {mask_path}")
    print(f"有效布面 patch: {len(valid_scores)}/{valid_grid.size}")
    print(f"patch 分数范围: {valid_scores.min():.6f} - {valid_scores.max():.6f}")
    print(f"PatchCore 整图分数: {image_score:.6f}")
    print(f"异常阈值: {threshold:.6f}")

    if image_score <= threshold:
        print("检测正常，不生成可视化结果")
        return

    score_grid = make_score_grid(valid_grid, valid_scores)
    anomaly_map = make_anomaly_map(score_grid, valid_grid)
    main_box = find_main_red_region(anomaly_map)
    detection_result = draw_detection_result(image, main_box)
    heatmap_image = make_heatmap_image(image, anomaly_map)

    output_dir.mkdir(parents=True, exist_ok=True)
    for old_name in (
        "patch_scores.npy",
        "anomaly_map.npy",
        "image_score.npy",
        "raw_heatmap.jpg",
        "overlay.jpg",
        "comparison.jpg",
    ):
        (output_dir / old_name).unlink(missing_ok=True)

    detection_path = output_dir / "detection.jpg"
    heatmap_path = output_dir / "heatmap.jpg"
    if not cv2.imwrite(str(detection_path), detection_result):
        raise RuntimeError(f"结果保存失败: {detection_path}")
    if not cv2.imwrite(str(heatmap_path), heatmap_image):
        raise RuntimeError(f"热力图保存失败: {heatmap_path}")

    print(f"已标注主要异常区域: {main_box is not None}")
    print(f"结果已保存: {detection_path}")
    print(f"热力图已保存: {heatmap_path}")


if __name__ == "__main__":
    main()
