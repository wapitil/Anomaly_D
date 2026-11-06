import logging
from pathlib import Path

import cv2
import numpy as np

from core.vision.bpu import (
    DEFAULT_MODEL_PATH,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    BpuFeatureExtractor,
)
from core.vision.fabric import make_output_pair

logger = logging.getLogger(__name__)

PATCH_COLUMNS = 40
PATCH_ROWS = 23
PATCHCORE_CHANNELS = 384
PATCH_COUNT = PATCH_ROWS * PATCH_COLUMNS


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
    """
    input:
      layer2: (1, 128, 23, 40) 特征图中的某一个位置的128维特征
      layer3: (1, 256, 12, 20)
    output:
      embedding: (920, 384)
    """
    # 这里我们关注的纹理，因此使用平均池化
    # 新特征值 = 周围 9 个位置的平均值，这里的平均池化不会改变shape
    layer2_pooled = _average_pool_3x3(layer2)
    layer3_pooled = _average_pool_3x3(layer3)

    # 把 layer3 通过线性插值 resize 成 23x40 网格
    layer3_resized = cv2.resize(
        layer3_pooled,
        (PATCH_COLUMNS, PATCH_ROWS),
        interpolation=cv2.INTER_LINEAR,
    )
    # 沿着通道的方向拼接 layer2 layer3 （23,40,128+256)
    embedding = np.concatenate((layer2_pooled, layer3_resized), axis=2)
    # 最后展开前两个通道 patch (23*40,384)
    return embedding.reshape(-1, PATCHCORE_CHANNELS).astype(np.float32, copy=True)


def make_valid_patch_grid(mask):
    expected_shape = (IMAGE_HEIGHT, IMAGE_WIDTH)
    if mask.shape != expected_shape:
        raise ValueError(f"mask shape 不对: {mask.shape}")

    x_centers = np.clip(
        np.rint((np.arange(PATCH_COLUMNS) + 0.5) * IMAGE_WIDTH / PATCH_COLUMNS - 0.5),
        0,
        IMAGE_WIDTH - 1,
    ).astype(np.int32)
    y_centers = np.clip(
        np.rint((np.arange(PATCH_ROWS) + 0.5) * IMAGE_HEIGHT / PATCH_ROWS - 0.5),
        0,
        IMAGE_HEIGHT - 1,
    ).astype(np.int32)
    return mask[np.ix_(y_centers, x_centers)] > 0


class ExactNearestIndex:
    def __init__(self, normal_features, chunk_size=4096):
        """
        normal_features: (5612,384) 正常特征库
        chunk_size 每一组最多包含 4096 个特征
        """
        normal_features = np.asarray(normal_features, dtype=np.float32)
        if normal_features.ndim != 2 or normal_features.shape[1] != PATCHCORE_CHANNELS:
            raise ValueError(f"normal_features shape 不对: {normal_features.shape}")
        self.features = np.ascontiguousarray(normal_features)

        # 提前计算好 normal bank 中每个向量的平方长度，避免后续重复计算，浪费性能
        self.squared_norms = np.sum(self.features * self.features, axis=1)
        self.chunk_size = chunk_size

    def search(self, query_features):
        """
        query_features: (Q,384) 当前图片的有效 特征库
        Q:1～920 当前图片有效 Patch 数量
        """
        query_features = np.ascontiguousarray(query_features, dtype=np.float32)
        if not len(query_features):
            raise RuntimeError("当前画面没有有效布面 patch")

        # 初始化
        best_squared = np.full(len(query_features), np.inf, dtype=np.float32)
        best_indices = np.full(len(query_features), -1, dtype=np.int32)
        query_squared = np.sum(query_features * query_features, axis=1)[:, None]

        for start in range(0, len(self.features), self.chunk_size):
            # 第一轮: (4096, 384) 第二轮: (1516, 384)
            feature_chunk = self.features[start : start + self.chunk_size]
            norm_chunk = self.squared_norms[start : start + self.chunk_size][None, :]

            # 平方距离展开 ||q - n||² = ||q||² + ||n||² - 2(q · n) 这里是为了减少计算量
            # query_features @ feature_chunk.T 矩阵乘法
            squared = (
                query_squared + norm_chunk - 2.0 * (query_features @ feature_chunk.T)
            )  #   squared.shape = (Q, 4096)

            squared = np.maximum(squared, 0.0)  # 防止浮点数误差出现小于0的情况

            # 找到每一行中最小距离并返回位置
            # squared 的行数永远等于 Q，因此即使 chunk 不一样大，但依旧可以得到每一行中的最小值
            chunk_indices = np.argmin(squared, axis=1)
            rows = np.arange(len(query_features))
            chunk_best = squared[rows, chunk_indices]  # 得到每一行中的最小值
            better = chunk_best < best_squared  # bool 数组

            # 只更新那些在新 chunk 里找到更近距离的查询点，没找到更近的保持不变
            best_squared[better] = chunk_best[better]
            best_indices[better] = start + chunk_indices[better]

        # 把每个查询点和最近邻点的特征向量做减法，然后对每一行算欧氏距离
        # Note: 这里。。。我还没有找到更让我信服的解释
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
    return image


def _read_training_mask(image_path, mask_dir):
    mask_path = mask_dir / image_path.name
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise RuntimeError(f"正常图片 mask 读取失败: {mask_path}")
    return mask


def has_bright_spot(image, mask, bright=185, max_pixels=1500):
    """布面里出现孤立亮斑（飞絮、反光一闪而过）时返回 True。

    亮区很小但确实存在 -> 脏帧，建库前剔掉；
    亮区很大（毛边、过曝）-> 场景本身的样子，不算脏。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    full_mask = cv2.resize(
        mask,
        (gray.shape[1], gray.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    count = int(((gray > bright) & (full_mask > 0)).sum())
    return 0 < count <= max_pixels


def _calibrate_threshold(
    image_features,
    memory_features,
    memory_image_indices,
    threshold_scale,
):
    image_scores = []
    for image_index, queries in enumerate(image_features):
        comparison = memory_features[memory_image_indices != image_index]
        distances, _ = ExactNearestIndex(comparison).search(queries)
        image_scores.append(float(distances.max()))

    return float(max(image_scores) * threshold_scale)


def build_normal_bank(
    image_dir,
    bank,
    mask_dir=None,
    model_path=DEFAULT_MODEL_PATH,
    coreset_ratio=0.10,
    random_seed=20260727,
    threshold_scale=1.10,
    color_threshold=24,
    fabric_colors=None,
):
    image_paths = _find_images(image_dir)
    if len(image_paths) < 2:
        raise RuntimeError(f"正常样本图片少于 2 张: {image_dir}")
    if fabric_colors is None:
        raise RuntimeError("缺少本轮学习得到的布面参考颜色")

    mask_dir = Path(mask_dir) if mask_dir else Path(image_dir) / "masks"

    # 先剔掉撞上飞絮/反光亮斑的帧，剩下的才参与建库。
    clean_images = []
    for image_path in image_paths:
        image = _read_training_image(image_path)
        mask = _read_training_mask(image_path, mask_dir)
        if has_bright_spot(image, mask):
            logger.warning("画面里有亮斑，这张正常样本不参与建库: %s", image_path)
            continue
        clean_images.append((image_path, image, mask))

    if len(clean_images) < 2:
        raise RuntimeError(f"剔除亮斑帧后正常样本不足 2 张: {image_dir}")

    image_features = []
    all_image_indices = []

    # 提取正常图特征
    extractor = BpuFeatureExtractor(model_path=model_path)
    extractor.start()
    try:
        for image_path, image, mask in clean_images:
            model_image, _ = make_output_pair(image, mask)
            valid_grid = make_valid_patch_grid(mask)

            # 提取 layer2 layer3 并 融合特征
            layer2, layer3 = extractor.extract(model_image)
            patches = make_patch_embeddings(layer2, layer3)
            valid_features = patches[valid_grid.reshape(-1)]
            image_index = len(image_features)
            image_features.append(valid_features)
            all_image_indices.append(
                np.full(len(valid_features), image_index, dtype=np.int32)
            )
            logger.info(
                "PatchCore 特征已提取: %s valid_patches=%d/%d",
                image_path,
                len(valid_features),
                PATCH_COUNT,
            )
    finally:
        extractor.close()

    # 把image_features中的所有特征沿着第一维连接
    #  all_features.shape = (55200, 384)
    all_features = np.concatenate(image_features)
    all_image_indices = np.concatenate(all_image_indices)

    # 选取10%的特征
    selected_count = max(1, round(len(all_features) * coreset_ratio))
    random = np.random.default_rng(random_seed)
    selected = random.choice(len(all_features), size=selected_count, replace=False)
    memory_features = all_features[selected]
    memory_image_indices = all_image_indices[selected]

    # 校准异常阈值
    # 计算每个正常patch 到其他正常 patch 的最近邻距离
    # 找到最大值确定为阈值
    threshold = _calibrate_threshold(
        image_features,
        memory_features,
        memory_image_indices,
        threshold_scale,
    )

    # 存放 memory bank
    bank.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = bank.with_name(bank.name + ".tmp.npz")

    # 压缩特征
    np.savez_compressed(
        temporary_path,
        normal_features=memory_features,
        threshold=np.asarray(threshold, dtype=np.float32),
        color_threshold=np.asarray(color_threshold, dtype=np.float32),
        fabric_colors=np.asarray(fabric_colors, dtype=np.float32),
        feature_layer=np.asarray("patchcore_layer2_layer3"),
        input_preprocessing=np.asarray("fabric_context_v1"),
    )

    # 替换旧特征
    temporary_path.replace(bank)
    logger.info("PatchCore normal bank 已保存: %s", bank)

    logger.info(
        "PatchCore 建库完成: images=%d (剔除 %d 张亮斑帧) candidates=%d memory=%d threshold=%.6f",
        len(clean_images),
        len(image_paths) - len(clean_images),
        len(all_features),
        len(memory_features),
        threshold,
    )
    return bank
