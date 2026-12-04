"""纯逻辑：EfficientAD 三特征 → 异常图、分数、阈值、连通域画框。

不 import 任何硬件模块，只依赖 numpy/cv2，可在 PC 上单测。
后处理算法沿用 evaluate_bin.py 在板端验证过的实现，仅做模块拆分。
常数来自 postprocess.npz（与 BIN 同一 checkpoint），路径由调用方解析。
"""

import cv2
import numpy as np

PAD = 4
WIDTH, HEIGHT = 640, 360  # 模型输入尺寸，异常图目标尺寸


def load_constants(path):
    with np.load(str(path)) as data:
        return {name: float(data[name]) for name in data.files}


def make_map(teacher, student, ae, constants):
    """三特征 → 640x360 原始异常图。

    学生前半通道对教师、后半通道对自编码器，分别做逐像素均方距离、
    pad 后插值回全尺寸、按训练分位数归一，再取两路平均。
    """
    channels = teacher.shape[1]
    st = np.mean((teacher - student[:, :channels]) ** 2, axis=1)[0]
    stae = np.mean((ae - student[:, channels:]) ** 2, axis=1)[0]
    st = cv2.resize(np.pad(st, PAD), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    stae = cv2.resize(np.pad(stae, PAD), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    st = 0.1 * (st - constants["qa_st"]) / (constants["qb_st"] - constants["qa_st"])
    stae = 0.1 * (stae - constants["qa_ae"]) / (constants["qb_ae"] - constants["qa_ae"])
    return 0.5 * (st + stae)


def raw_threshold(constants, score_threshold):
    """把 0~1 的分数阈值换算回原始异常图上的绝对阈值。"""
    return constants["image_threshold"] + (score_threshold - 0.5) * (
        constants["image_max"] - constants["image_min"]
    )


def to_score(raw_max, constants):
    """原始异常图最大值 → 0~1 分数，image_threshold 处为 0.5。"""
    span = constants["image_max"] - constants["image_min"]
    if span <= 0:
        return 0.0
    return float(
        np.clip((raw_max - constants["image_threshold"]) / span + 0.5, 0, 1)
    )


def apply_mask(anomaly_map, mask):
    """将不参与检测的区域压到全图最低值。"""
    height = int(mask.get("corner_height", 0))
    width = int(mask.get("corner_width", 0))
    border = int(mask.get("border", 0))
    top_rows = int(mask.get("top_rows", 0))
    keep_top = int(mask.get("keep_top", 0))
    if keep_top and not 0 < keep_top <= anomaly_map.shape[0]:
        raise ValueError("mask.keep_top 必须在异常图高度范围内")
    if not (height and width or border or top_rows or keep_top):
        return anomaly_map
    out = anomaly_map.copy()
    floor = float(out.min())
    if keep_top:
        out[keep_top:, :] = floor
    if top_rows:
        out[:top_rows, :] = floor
    if height and width:
        out[:height, :width] = floor
        out[:height, -width:] = floor
        out[-height:, :width] = floor
        out[-height:, -width:] = floor
    if border:
        out[:border, :] = floor
        out[-border:, :] = floor
        out[:, :border] = floor
        out[:, -border:] = floor
    return out


def anomaly_box(anomaly_map, threshold):
    """异常区域最大连通域的包围盒 [x1, y1, x2, y2]，无异常返回 None。"""
    active = (anomaly_map > threshold).astype(np.uint8)
    if not np.any(active):
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(active, 8)
    if count <= 1:
        return None
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _ = stats[index]
    return [int(x), int(y), int(x + w), int(y + h)]
