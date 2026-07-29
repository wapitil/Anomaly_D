import logging
from pathlib import Path

import cv2
import numpy as np

from vision.bpu import (
    DEFAULT_MODEL_PATH,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    BpuFeatureExtractor,
)

logger = logging.getLogger(__name__)

PATCH_COLUMNS = 40
PATCH_ROWS = 23
PATCHCORE_CHANNELS = 384


def _average_pool_3x3(feature_map):
    channels_last = np.transpose(feature_map[0], (1, 2, 0))
    pooled = cv2.boxFilter(
        channels_last,
        -1,
        (3, 3),
        normalize=True,
        borderType=cv2.BORDER_CONSTANT,
    )
    if pooled.ndim == 2:
        pooled = pooled[:, :, None]
    return pooled


def make_patch_embeddings(layer2, layer3):
    layer2_pooled = _average_pool_3x3(layer2)
    layer3_pooled = _average_pool_3x3(layer3)
    layer3_resized = cv2.resize(
        layer3_pooled,
        (PATCH_COLUMNS, PATCH_ROWS),
        interpolation=cv2.INTER_LINEAR,
    )
    embedding = np.concatenate((layer2_pooled, layer3_resized), axis=2)
    return embedding.reshape(-1, PATCHCORE_CHANNELS).astype(np.float32, copy=True)


def make_valid_patch_grid(mask, minimum_fabric_ratio=0.95):
    expected_shape = (IMAGE_HEIGHT, IMAGE_WIDTH)
    if mask.shape != expected_shape:
        raise ValueError(f"mask shape 不对: {mask.shape}")
    fabric = mask.astype(np.float32) / 255.0
    ratios = cv2.resize(
        fabric,
        (PATCH_COLUMNS, PATCH_ROWS),
        interpolation=cv2.INTER_AREA,
    )
    return ratios >= minimum_fabric_ratio


class ExactNearestIndex:
    def __init__(self, normal_features, chunk_size=4096):
        normal_features = np.asarray(normal_features, dtype=np.float32)
        if normal_features.ndim != 2 or normal_features.shape[1] != PATCHCORE_CHANNELS:
            raise ValueError(f"normal_features shape 不对: {normal_features.shape}")
        self.features = np.ascontiguousarray(normal_features)
        self.squared_norms = np.sum(self.features * self.features, axis=1)
        self.chunk_size = chunk_size

    def search(self, query_features):
        query_features = np.ascontiguousarray(query_features, dtype=np.float32)
        if not len(query_features):
            raise RuntimeError("当前画面没有有效布面 patch")

        best_squared = np.full(len(query_features), np.inf, dtype=np.float32)
        best_indices = np.full(len(query_features), -1, dtype=np.int32)
        query_squared = np.sum(query_features * query_features, axis=1)[:, None]

        for start in range(0, len(self.features), self.chunk_size):
            feature_chunk = self.features[start : start + self.chunk_size]
            norm_chunk = self.squared_norms[start : start + self.chunk_size][None, :]
            squared = (
                query_squared + norm_chunk - 2.0 * (query_features @ feature_chunk.T)
            )
            squared = np.maximum(squared, 0.0)
            chunk_indices = np.argmin(squared, axis=1)
            rows = np.arange(len(query_features))
            chunk_best = squared[rows, chunk_indices]
            better = chunk_best < best_squared
            best_squared[better] = chunk_best[better]
            best_indices[better] = start + chunk_indices[better]

        nearest = self.features[best_indices]
        distances = np.linalg.norm(query_features - nearest, axis=1)
        return distances.astype(np.float32), best_indices


def _find_images(directory):
    paths = []
    for suffix in ("*.jpg", "*.jpeg", "*.png"):
        paths.extend(directory.glob(suffix))
    return sorted(paths)


def _read_training_image(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"正常图片读取失败: {image_path}")
    expected_shape = (IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    if image.shape != expected_shape:
        raise RuntimeError(
            f"正常图片必须是 {IMAGE_WIDTH}x{IMAGE_HEIGHT}: "
            f"{image_path}, 当前 shape={image.shape}"
        )
    return image


def _calibrate_threshold(
    all_features,
    all_source_indices,
    memory_features,
    memory_source_indices,
    image_count,
    threshold_scale,
):
    image_scores = []
    for image_index in range(image_count):
        queries = all_features[all_source_indices == image_index]
        comparison = memory_features[memory_source_indices != image_index]
        if not len(comparison):
            raise RuntimeError("正常图片数量不足，无法排除同图特征计算阈值")
        distances, _ = ExactNearestIndex(comparison).search(queries)
        image_scores.append(float(distances.max()))
    threshold = max(image_scores) * threshold_scale
    return float(threshold), np.asarray(image_scores, dtype=np.float32)


def build_normal_bank(
    image_dir,
    memory_bank_path,
    model_path=DEFAULT_MODEL_PATH,
    coreset_ratio=0.10,
    random_seed=20260727,
    threshold_scale=1.10,
):
    image_dir = Path(image_dir)
    memory_bank_path = Path(memory_bank_path)
    image_paths = _find_images(image_dir)
    if len(image_paths) < 2:
        raise RuntimeError(f"正常样本图片少于 2 张: {image_dir}")

    all_features = []
    all_source_indices = []
    all_positions = []
    rows, columns = np.indices((PATCH_ROWS, PATCH_COLUMNS))
    positions = np.column_stack((rows.ravel(), columns.ravel())).astype(np.int16)

    extractor = BpuFeatureExtractor(model_path=model_path)
    extractor.start()
    try:
        for image_index, image_path in enumerate(image_paths):
            image = _read_training_image(image_path)
            layer2, layer3 = extractor.extract(image)
            patches = make_patch_embeddings(layer2, layer3)
            all_features.append(patches)
            all_source_indices.append(
                np.full(len(patches), image_index, dtype=np.int32)
            )
            all_positions.append(positions.copy())
            logger.info("PatchCore 特征已提取: %s", image_path)
    finally:
        extractor.close()

    all_features = np.concatenate(all_features).astype(np.float32)
    all_source_indices = np.concatenate(all_source_indices)
    all_positions = np.concatenate(all_positions)
    selected_count = max(1, round(len(all_features) * coreset_ratio))
    random = np.random.default_rng(random_seed)
    selected = np.sort(
        random.choice(len(all_features), size=selected_count, replace=False)
    )
    memory_features = all_features[selected]
    memory_source_indices = all_source_indices[selected]
    memory_positions = all_positions[selected]

    threshold, calibration_scores = _calibrate_threshold(
        all_features,
        all_source_indices,
        memory_features,
        memory_source_indices,
        len(image_paths),
        threshold_scale,
    )
    metadata = {
        "normal_features": memory_features,
        "source_image_index": memory_source_indices,
        "patch_positions": memory_positions,
        "image_names": np.asarray([path.name for path in image_paths]),
        "threshold": np.asarray(threshold, dtype=np.float32),
        "calibration_image_scores": calibration_scores,
        "threshold_scale": np.asarray(threshold_scale, dtype=np.float32),
        "feature_layer": np.asarray("patchcore_layer2_layer3"),
        "feature_shape": np.asarray([PATCH_ROWS, PATCH_COLUMNS, 384], dtype=np.int32),
        "input_format": np.asarray(
            "320x180_bgr_to_rgb_imagenet_normalized_nchw_float32"
        ),
        "local_pooling": np.asarray("avg_pool2d_3x3_stride1_padding1"),
        "feature_normalization": np.asarray("none"),
        "training_mask": np.asarray("not_used_full_fabric_images"),
        "selection_method": np.asarray("random_without_replacement"),
        "coreset_ratio": np.asarray(coreset_ratio, dtype=np.float32),
        "random_seed": np.asarray(random_seed, dtype=np.int32),
        "original_feature_count": np.asarray(len(all_features), dtype=np.int32),
    }

    memory_bank_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = memory_bank_path.with_name(memory_bank_path.name + ".tmp.npz")
    np.savez_compressed(temporary_path, **metadata)
    temporary_path.replace(memory_bank_path)
    logger.info("PatchCore normal bank 已保存: %s", memory_bank_path)

    logger.info(
        "PatchCore 建库完成: images=%d candidates=%d memory=%d threshold=%.6f",
        len(image_paths),
        len(all_features),
        len(memory_features),
        threshold,
    )
    return memory_bank_path
