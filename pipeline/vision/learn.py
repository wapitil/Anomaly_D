"""学习链路：先采正常样本帧（Recorder），再建 PatchCore 正常库（build_bank）。

一条链路两步：
1. 车跑两趟，每隔 0.5 秒存一帧 320x180 图；
2. 帧过亮斑过滤（has_bright_spot 剔飞絮脏帧）后，提特征、抽 coreset、
   算异常阈值，存成 bank 文件。

没有布面分割：整帧缩放直接喂模型，毛边和背景在两趟学习里都会被采进
bank 当成正常学掉。历史分割方案见 backup/fabric_mask/roi.py。
"""

import logging
from pathlib import Path

import cv2
import numpy as np

from pipeline.vision.camera import open_camera
from pipeline.vision.model import (
    DEFAULT_MODEL_PATH,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    BpuFeatureExtractor,
    prep_frame,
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


class Trip:
    """一趟行程的状态记账：防重入开始、空趟不计、完成判定。

    谁在"按趟干活"谁就持有一个 Trip；Recorder 用它数学习趟数。
    """

    def __init__(self, total):
        self.total = total  # 一共要跑几趟
        self.done = 0  # 已完成几趟
        self.active = False  # 本趟进行中
        self.frames = 0  # 本趟已存帧数

    def start(self):
        """开始一趟。已在进行中时返回 False（事件抖动防重入）。"""
        if self.active:
            return False
        self.active = True
        self.frames = 0
        return True

    def finish(self):
        """结束一趟。不在趟中或空趟（一帧没干）都返回 False 且不计入。"""
        if not self.active:
            return False
        self.active = False
        if self.frames == 0:
            return False
        self.done += 1
        return True

    def complete(self):
        return self.done >= self.total


class Recorder:
    """车跑两趟，每 0.5 秒存一张 320x180 图，作为正常库的原料。

    只管"怎么采、采成什么样"；0.5s 的节奏在 worker 的 _tick_if_due 里。
    """

    def __init__(self, image_dir, total=2):
        self.image_dir = Path(image_dir)
        self.trip = Trip(total)
        self._cap = None

    def prepare(self):
        """清空上次图片，提前打开相机（open_camera 内部已预热 5 帧）。"""
        self.close()

        # 清空 image_dir 里的 *.png
        self.image_dir.mkdir(parents=True, exist_ok=True)
        for p in self.image_dir.glob("*.png"):
            p.unlink()

        self.trip = Trip(self.trip.total)
        self._cap = open_camera()
        logger.info("正常学习目录已准备: %s", self.image_dir)

    def start_trip(self):
        """车离开出发位后开始记录本趟；事件抖动时静默忽略。"""
        self.trip.start()

    def finish_trip(self):
        """车到停车位后结束本趟。空趟或重复的到达事件返回 False。"""
        if not self.trip.finish():
            logger.warning("本趟没有采到帧，不计入学习趟数")
            return False
        return True

    def close(self):
        "防止上一个任务还占着相机"
        self.trip.active = False
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def capture_once(self):
        """固定周期到达时拍一张，缩到模型输入尺寸落盘。"""
        ok, frame = self._cap.read()
        if not ok:
            raise RuntimeError("摄像头读取画面失败")

        image_path = self.image_dir / (
            f"trip{self.trip.done + 1:02d}_{self.trip.frames:04d}.png"
        )
        self.trip.frames += 1

        small = cv2.resize(
            frame, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA
        )
        if not cv2.imwrite(str(image_path), small):
            raise RuntimeError(f"正常样本保存失败: {image_path}")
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


def _resolve_images(image_dir, images):
    """把"清单"或"目录"统一成一份存在且排好序的图片路径列表。

    images 为 None 时扫目录（生产学习的老路子）；
    给了清单就只认清单里的文件，相对路径按 image_dir 解析。
    """
    if images is None:
        return _find_images(image_dir)

    base = Path(image_dir)
    resolved = sorted(
        Path(name) if Path(name).is_absolute() else base / name for name in images
    )
    missing = [str(path) for path in resolved if not path.is_file()]
    if missing:
        raise RuntimeError(f"清单里有 {len(missing)} 张图找不到: {missing[:3]}")
    return resolved


def build_bank(
    image_dir,
    bank,
    model_path=DEFAULT_MODEL_PATH,
    coreset_ratio=0.10,
    random_seed=20260727,
    threshold_scale=1.10,
    images=None,
    progress=None,
    bright_filter=True,
):
    """把挑好的正常样本建成 PatchCore 正常库（含异常阈值）。

    image_dir:    图片所在目录（生产是 data/normal）。
    images:       可选的文件清单，只建这些图；None 表示目录里的全都用。
                  人工筛选过的批次走这条（体检台产出的 kept.json）。
    progress:     可选回调 progress(done, total, note)，给网页显示进度用。
    bright_filter: 是否自动剔掉撞上亮斑的帧。生产学习任务无人值守，要开；
                  人工逐帧挑过的批次应关掉——人已经筛过，程序再自作主张
                  按一个粗糙判据删图，反而会删掉好帧。

    缩放交给 prep_frame，所以目录里放原图或缩好的图都能建库，
    换输入尺寸不用重采、重导。

    返回一份统计（images / skipped / bright_spot / patches / memory / threshold / bank）。
    """
    image_paths = _resolve_images(image_dir, images)
    if len(image_paths) < 2:
        raise RuntimeError(f"正常样本图片少于 2 张: {image_dir}")

    image_features = []
    all_image_indices = []
    skipped = 0
    bright_spot = 0

    # 一张一张读、判亮斑、缩放、提特征，读完就丢——原图 400 张不驻留内存。
    extractor = BpuFeatureExtractor(model_path=model_path)
    extractor.start()
    try:
        for order, image_path in enumerate(image_paths, start=1):
            image = _read_image(image_path)
            spotty = has_bright_spot(image)
            if spotty:
                bright_spot += 1
                if bright_filter:
                    skipped += 1
                    logger.warning(
                        "画面里有亮斑，这张正常样本不参与建库: %s", image_path
                    )
                    if progress is not None:
                        progress(
                            order, len(image_paths), f"跳过亮斑帧 {image_path.name}"
                        )
                    continue
                logger.debug("这张判出亮斑但人工已筛过，照用: %s", image_path)

            layer2, layer3 = extractor.extract(prep_frame(image))
            patches = fuse(layer2, layer3)
            image_index = len(image_features)
            image_features.append(patches)
            all_image_indices.append(np.full(len(patches), image_index, dtype=np.int32))
            logger.info(
                "特征已提取: %s patches=%d/%d",
                image_path,
                len(patches),
                PATCH_COUNT,
            )
            if progress is not None:
                progress(
                    order, len(image_paths), f"已提特征 {order}/{len(image_paths)}"
                )
    finally:
        extractor.close()

    if len(image_features) < 2:
        raise RuntimeError(
            f"可用正常样本不足 2 张: {image_dir}（剔除亮斑 {skipped} 张）"
        )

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
    if progress is not None:
        progress(len(image_paths), len(image_paths), "校准阈值（这一步最慢）")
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
        "建库完成: images=%d (剔除 %d 张亮斑帧, 检出亮斑共 %d 张) patches=%d memory=%d threshold=%.6f",
        len(image_features),
        skipped,
        bright_spot,
        len(all_features),
        len(memory_features),
        threshold,
    )
    return {
        "bank": str(bank),
        "images": len(image_features),
        "skipped": skipped,
        "bright_spot": bright_spot,
        "patches": len(all_features),
        "memory": len(memory_features),
        "threshold": float(threshold),
    }
