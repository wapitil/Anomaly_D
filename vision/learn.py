"""学习链路：先采正常样本帧（Recorder），再建 PatchCore 正常库（build_bank）。

一条链路两步：
1. 车跑两趟，每隔 0.5 秒存一帧 320x180 图；
2. 帧过亮斑过滤（has_bright_spot 剔飞絮脏帧）后，提特征、抽 coreset、
   算异常阈值，存成 bank 文件。

没有布面分割：整帧缩放直接喂模型，毛边和背景在两趟学习里都会被采进
bank 当成正常学掉。历史分割方案见 backup/fabric_mask/roi.py。
"""

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from vision.camera import open_camera
from vision.model import (
    DEFAULT_MODEL_PATH,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    BpuFeatureExtractor,
)

logger = logging.getLogger(__name__)

CAPTURE_INTERVAL = 0.5

PATCH_ROWS = 23
PATCH_COLUMNS = 40
EMBED_DIM = 384
PATCH_COUNT = PATCH_ROWS * PATCH_COLUMNS


# ---------------------------------------------------------------------------
# 第一步：正常样本采帧
# ---------------------------------------------------------------------------


class Recorder:
    """车跑两趟，每 0.5 秒存一张 320x180 图，作为正常库的原料。"""

    def __init__(self, image_dir, learning_trips=2, start_delay_seconds=0):
        self.image_dir = Path(image_dir)
        self.learning_trips = learning_trips
        self.start_delay_seconds = start_delay_seconds
        self.is_recording = False
        self.saved_count = 0
        self.completed_trips = 0
        self.current_frame_count = 0
        self._cap = None
        self._recording_starts_at = None

    def prepare(self):
        """清空上次图片，提前打开并预热本次学习使用的摄像头。"""
        self.close()
        self.image_dir.mkdir(parents=True, exist_ok=True)

        for image_path in self.image_dir.glob("*.png"):
            image_path.unlink()

        self.saved_count = 0
        self.completed_trips = 0
        self.current_frame_count = 0
        self._recording_starts_at = None
        self._cap = open_camera()

        # 摄像头在车出发前预热，首帧延迟不会改变学习帧号。
        for _ in range(5):
            self._cap.read()
        logger.info("正常学习目录已准备: %s", self.image_dir)

    def start_trip(self):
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
        """车到停车位后结束本趟。没有采到帧的趟不计入。"""
        self.is_recording = False
        self._recording_starts_at = None

        if self.current_frame_count == 0:
            logger.warning("本趟在等待期间结束，没有计入学习趟数")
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

        trip_number = self.completed_trips + 1
        image_path = self.image_dir / (
            f"trip{trip_number:02d}_{self.current_frame_count:04d}.png"
        )
        self.current_frame_count += 1

        small = cv2.resize(
            frame, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA
        )
        if not cv2.imwrite(str(image_path), small):
            raise RuntimeError(f"正常样本保存失败: {image_path}")
        self.saved_count += 1
        logger.info("已保存正常样本: %s", image_path)


# ---------------------------------------------------------------------------
# 第二步：Patch 特征与正常库
# ---------------------------------------------------------------------------


def _pool_3x3(feature_map):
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


def fuse(layer2, layer3):
    """两层特征融合成每个 patch 一个向量。

    input:
      layer2: (1, 128, 23, 40)
      layer3: (1, 256, 12, 20)
    output: (920, 384)
    """
    # 关注纹理，用平均池化：新特征值 = 周围 9 个位置的平均值，不改变 shape
    layer2_pooled = _pool_3x3(layer2)
    layer3_pooled = _pool_3x3(layer3)

    # 把 layer3 通过线性插值 resize 成 23x40 网格
    layer3_resized = cv2.resize(
        layer3_pooled,
        (PATCH_COLUMNS, PATCH_ROWS),
        interpolation=cv2.INTER_LINEAR,
    )
    # 沿着通道的方向拼接 layer2 layer3 （23,40,128+256)
    embedding = np.concatenate((layer2_pooled, layer3_resized), axis=2)
    # 最后展开前两个维度 patch (23*40, 384)
    return embedding.reshape(-1, EMBED_DIM).astype(np.float32, copy=True)


class Nearest:
    """正常库最近邻查询：每个查询向量返回到库里最近点的欧氏距离。"""

    def __init__(self, features, chunk_size=4096):
        """
        features: (5612, 384) 正常特征库
        chunk_size 每一组最多包含 4096 个特征
        """
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != EMBED_DIM:
            raise ValueError(f"features shape 不对: {features.shape}")
        self.features = np.ascontiguousarray(features)

        # 提前算好每个库向量的平方长度，避免后面重复计算
        self.squared_norms = np.sum(self.features * self.features, axis=1)
        self.chunk_size = chunk_size

    def search(self, queries):
        """
        queries: (Q, 384) 当前画面的 patch 特征
        返回 (距离数组, 最近点下标)
        """
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        if not len(queries):
            raise RuntimeError("当前画面没有 patch")

        best_squared = np.full(len(queries), np.inf, dtype=np.float32)
        best_indices = np.full(len(queries), -1, dtype=np.int32)
        query_squared = np.sum(queries * queries, axis=1)[:, None]

        for start in range(0, len(self.features), self.chunk_size):
            feature_chunk = self.features[start : start + self.chunk_size]
            norm_chunk = self.squared_norms[start : start + self.chunk_size][None, :]

            # 平方距离展开 ||q - n||² = ||q||² + ||n||² - 2(q · n)，减少计算量
            squared = query_squared + norm_chunk - 2.0 * (queries @ feature_chunk.T)
            squared = np.maximum(squared, 0.0)  # 防浮点误差出现负值

            chunk_indices = np.argmin(squared, axis=1)
            rows = np.arange(len(queries))
            chunk_best = squared[rows, chunk_indices]
            better = chunk_best < best_squared

            # 只更新在这一组里变得更近的查询点
            best_squared[better] = chunk_best[better]
            best_indices[better] = start + chunk_indices[better]

        nearest = self.features[best_indices]
        distances = np.linalg.norm(queries - nearest, axis=1)
        return distances.astype(np.float32), best_indices


def has_bright_spot(image, bright=185, max_pixels=1500):
    """画面里出现孤立亮斑（飞絮、反光一闪而过）时返回 True。

    亮区很小但确实存在 -> 脏帧，建库前剔掉；
    亮区很大（毛边、过曝）-> 场景本身的样子，不算脏。
    实测：飞絮斑 1920 宽下约 100~700px（剔除），毛边亮区约 25000px（保留）。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    count = int((gray > bright).sum())
    return 0 < count <= max_pixels


def _find_images(directory):
    paths = []
    for suffix in ("*.jpg", "*.jpeg", "*.png"):
        paths.extend(directory.glob(suffix))
    return sorted(paths)


def _read_image(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"正常图片读取失败: {image_path}")
    return image


def _max_score(image_features, memory_features, memory_image_indices):
    """留一法校准阈值：每张学习图的所有 patch 到其他图最近邻距离的最大值。"""
    image_scores = []
    for image_index, queries in enumerate(image_features):
        others = memory_features[memory_image_indices != image_index]
        distances, _ = Nearest(others).search(queries)
        image_scores.append(float(distances.max()))
    return max(image_scores)


def build_bank(
    image_dir,
    bank,
    model_path=DEFAULT_MODEL_PATH,
    coreset_ratio=0.10,
    random_seed=20260727,
    threshold_scale=1.10,
):
    """把采好的正常样本帧建成 PatchCore 正常库（含异常阈值）。

    撞上飞絮/反光亮斑的帧先剔掉，剩下的才参与建库。
    """
    image_paths = _find_images(image_dir)
    if len(image_paths) < 2:
        raise RuntimeError(f"正常样本图片少于 2 张: {image_dir}")

    # 先剔掉撞上飞絮/反光亮斑的帧。
    clean_images = []
    for image_path in image_paths:
        image = _read_image(image_path)
        if has_bright_spot(image):
            logger.warning("画面里有亮斑，这张正常样本不参与建库: %s", image_path)
            continue
        clean_images.append((image_path, image))

    if len(clean_images) < 2:
        raise RuntimeError(f"剔除亮斑帧后正常样本不足 2 张: {image_dir}")

    image_features = []
    all_image_indices = []

    extractor = BpuFeatureExtractor(model_path=model_path)
    extractor.start()
    try:
        for image_path, image in clean_images:
            layer2, layer3 = extractor.extract(image)
            patches = fuse(layer2, layer3)
            image_index = len(image_features)
            image_features.append(patches)
            all_image_indices.append(
                np.full(len(patches), image_index, dtype=np.int32)
            )
            logger.info(
                "特征已提取: %s patches=%d/%d",
                image_path,
                len(patches),
                PATCH_COUNT,
            )
    finally:
        extractor.close()

    # image_features 里的所有特征沿第一维拼接 (N*920, 384)
    all_features = np.concatenate(image_features)
    all_image_indices = np.concatenate(all_image_indices)

    # 随机抽 10% 当 memory bank
    selected_count = max(1, round(len(all_features) * coreset_ratio))
    random = np.random.default_rng(random_seed)
    selected = random.choice(len(all_features), size=selected_count, replace=False)
    memory_features = all_features[selected]
    memory_image_indices = all_image_indices[selected]

    # 校准异常阈值：正常 patch 到其他正常 patch 的最大最近邻距离 × 系数
    threshold = _max_score(image_features, memory_features, memory_image_indices)
    threshold *= threshold_scale

    bank.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = bank.with_name(bank.name + ".tmp.npz")
    np.savez_compressed(
        temporary_path,
        normal_features=memory_features,
        threshold=np.asarray(threshold, dtype=np.float32),
    )
    temporary_path.replace(bank)
    logger.info("normal bank 已保存: %s", bank)

    logger.info(
        "建库完成: images=%d (剔除 %d 张亮斑帧) patches=%d memory=%d threshold=%.6f",
        len(clean_images),
        len(image_paths) - len(clean_images),
        len(all_features),
        len(memory_features),
        threshold,
    )
    return bank
