"""学习链路：先采正常样本帧（NormalSampleRecorder），再建 PatchCore 正常库（build_normal_bank）。

一条链路两步：
1. 车跑两趟，每隔 0.5 秒存一帧布面图 + 布面 mask；
2. 全部帧过亮斑过滤后，提特征、抽 coreset、算异常阈值，存成 bank 文件。

使用方只需要关心 NormalSampleRecorder 和 build_normal_bank，其余都是它们的内部件。
"""

import logging
import time
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from vision.camera import open_camera
from vision.model import (
    DEFAULT_MODEL_PATH,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    BpuFeatureExtractor,
)
from vision.roi import (
    DEFAULT_COLOR_THRESHOLD,
    DEFAULT_FABRIC_POINTS,
    choose_fabric_reference_colors,
    estimate_color_threshold,
    find_fabric_mask,
    make_output_pair,
    sample_fabric_colors,
)

logger = logging.getLogger(__name__)

CAPTURE_INTERVAL = 0.5

PATCH_COLUMNS = 40
PATCH_ROWS = 23
PATCHCORE_CHANNELS = 384
PATCH_COUNT = PATCH_ROWS * PATCH_COLUMNS


# ---------------------------------------------------------------------------
# 第一步：正常样本采帧
# ---------------------------------------------------------------------------


class NormalSampleRecorder:
    """车跑两趟，每 0.5 秒存一张布面图和布面 mask，作为正常库的原料。"""

    def __init__(
        self,
        image_dir,
        learning_trips=2,
        output_size=(320, 180),
        fabric_points=DEFAULT_FABRIC_POINTS,
        color_threshold=DEFAULT_COLOR_THRESHOLD,
        safety_margin=0,
        start_delay_seconds=0,
        calibration_frames=5,
        minimum_fabric_ratio=0.80,
        minimum_valid_patches=40,
    ):
        self.image_dir = Path(image_dir)
        self.learning_trips = learning_trips
        self.output_size = output_size
        self.fabric_points = tuple(fabric_points)
        self.initial_color_threshold = color_threshold
        self.color_threshold = color_threshold
        self.safety_margin = safety_margin
        self.start_delay_seconds = start_delay_seconds
        self.calibration_frames = calibration_frames
        self.minimum_fabric_ratio = minimum_fabric_ratio
        self.minimum_valid_patches = minimum_valid_patches
        self.is_recording = False
        self.saved_count = 0
        self.completed_trips = 0
        self.current_frame_count = 0
        self._cap = None
        self._recording_starts_at = None
        self._color_threshold_calibrated = False
        self._color_threshold_samples = []
        self._fabric_color_samples = []
        self.fabric_colors = None

    def prepare_learning(self):
        """清空上次图片，提前打开并预热本次学习使用的摄像头。"""
        self.close()
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.mask_dir = self.image_dir / "masks"
        self.mask_dir.mkdir(parents=True, exist_ok=True)

        for image_path in self.image_dir.glob("normal_*.png"):
            image_path.unlink()
        for mask_path in self.mask_dir.glob("normal_*.png"):
            mask_path.unlink()

        self.saved_count = 0
        self.completed_trips = 0
        self.current_frame_count = 0
        self.color_threshold = self.initial_color_threshold
        self._recording_starts_at = None
        self._color_threshold_calibrated = False
        self._color_threshold_samples = []
        self._fabric_color_samples = []
        self.fabric_colors = None
        self._cap = open_camera()

        # 摄像头在车出发前预热，首帧延迟不会改变学习帧号。
        for _ in range(5):
            self._cap.read()
        logger.info("正常学习目录已准备: %s", self.image_dir)

    def start_recording(self):
        """车离开出发位后开始记录本趟。

        出发事件本身就代表「车动了」，起点停留段已被排除在窗口外，所以默认
        不再需要延时；start_delay_seconds 只在需要避开起步抖动的现场用。
        """
        if self.is_recording:
            return

        self.current_frame_count = 0
        self.is_recording = True
        self._recording_starts_at = time.monotonic() + self.start_delay_seconds
        logger.info(
            "第 %d/%d 趟开始学习（延时 %.1f 秒）",
            self.completed_trips + 1,
            self.learning_trips,
            self.start_delay_seconds,
        )

    def finish_trip(self):
        """车到停车位后结束本趟，并保存这一趟的完整布面判断结果。"""
        self.is_recording = False
        self._recording_starts_at = None

        if self.current_frame_count == 0:
            self.color_threshold = self.initial_color_threshold
            self._color_threshold_calibrated = False
            self._color_threshold_samples = []
            self._fabric_color_samples = []
            self.fabric_colors = None
            logger.warning("本趟在等待或标定期间结束，没有计入学习趟数")
            return False

        self.completed_trips += 1
        logger.info(
            "第 %d/%d 趟学习完成: frames=%d",
            self.completed_trips,
            self.learning_trips,
            self.current_frame_count,
        )
        return True

    def is_complete(self):
        return self.completed_trips >= self.learning_trips

    def close(self):
        self.is_recording = False
        self._recording_starts_at = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def capture_once(self):
        """固定周期到达时拍一张，处理结束后主循环继续接收位置事件。"""
        if time.monotonic() < self._recording_starts_at:
            self._cap.grab()
            return

        ok, frame = self._cap.read()
        if not ok:
            raise RuntimeError("摄像头读取画面失败")

        if not self._color_threshold_calibrated:
            threshold = estimate_color_threshold(
                frame, self.fabric_points, detection_size=self.output_size
            )
            self._color_threshold_samples.append(threshold)
            self._fabric_color_samples.extend(
                sample_fabric_colors(frame, self.fabric_points, self.output_size)
            )
            logger.info(
                "正在自动标定布面色差: %d/%d，本帧 %.2f",
                len(self._color_threshold_samples),
                self.calibration_frames,
                threshold,
            )
            if len(self._color_threshold_samples) >= self.calibration_frames:
                self.color_threshold = float(median(self._color_threshold_samples))
                self.fabric_colors = choose_fabric_reference_colors(
                    self._fabric_color_samples,
                    self.color_threshold,
                )
                self._color_threshold_calibrated = True
                logger.info(
                    "布面颜色和色差阈值标定完成: threshold=%.2f reference=%s，"
                    "下一帧开始保存正常样本",
                    self.color_threshold,
                    self.fabric_colors.round(1).tolist(),
                )
            return

        self._save_frame(frame)

    def _save_frame(self, frame):
        image, fabric_mask, mode, fabric_ratio, border_ratio = find_fabric_mask(
            frame,
            self.fabric_points,
            self.color_threshold,
            detection_size=self.output_size,
            safety_margin=self.safety_margin,
            reference_colors=self.fabric_colors,
        )

        trip_number = self.completed_trips + 1
        frame_index = self.current_frame_count
        self.current_frame_count += 1

        _, model_mask = make_output_pair(image.copy(), fabric_mask)
        valid_grid = make_valid_patch_grid(model_mask)
        valid_count = int(valid_grid.sum())
        final_fabric_ratio = cv2.countNonZero(model_mask) / model_mask.size
        if (
            final_fabric_ratio < self.minimum_fabric_ratio
            or valid_count < self.minimum_valid_patches
        ):
            logger.info(
                "学习帧 %d 布面太少，舍弃: mode=%s color_fabric=%.1f%% "
                "final_fabric=%.1f%% border=%.1f%% valid_patches=%d/%d",
                frame_index,
                mode,
                fabric_ratio * 100,
                final_fabric_ratio * 100,
                border_ratio * 100,
                valid_count,
                PATCH_COUNT,
            )
            return

        image_path = (
            self.image_dir / f"trip{trip_number:02d}_{frame_index:04d}_{mode}.png"
        )
        mask_path = self.mask_dir / image_path.name
        if not cv2.imwrite(str(image_path), image):
            raise RuntimeError(f"正常样本保存失败: {image_path}")
        if not cv2.imwrite(str(mask_path), model_mask):
            raise RuntimeError(f"正常样本 mask 保存失败: {mask_path}")
        self.saved_count += 1
        logger.info(
            "已保存布面样本: %d final_fabric=%.1f%% valid_patches=%d/%d",
            self.saved_count,
            final_fabric_ratio * 100,
            valid_count,
            PATCH_COUNT,
        )


# ---------------------------------------------------------------------------
# 第二步：Patch 特征与正常库
# ---------------------------------------------------------------------------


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
    """把采好的正常样本帧建成 PatchCore 正常库（含异常阈值）。

    撞上飞絮/反光亮斑的帧先剔掉（has_bright_spot），剩下的才参与建库。
    """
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
