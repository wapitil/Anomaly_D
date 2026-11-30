"""EfficientAD 三特征 BIN 推理与 CPU 后处理。

BIN 输入 640x360 packed NV12，输出 teacher / student / autoencoder 三个特征图。
推理接口用 hbm_runtime（RDK X5, RDK OS >= 3.5.0 板端自带，支持 featuremap 输入模型）；
后处理沿用 efficientad/evaluate_bin.py 在板端验证过的算法：
学生前 384 通道对教师，后 384 通道对自编码器，分别做均方距离、
插值回 640x360、按分位数归一，再取两路平均得到异常图。
边缘屏蔽、阈值和画框都可以在 config/pipeline.json 里配置。
"""

import logging
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from pipeline import config as app_config

LOG = logging.getLogger(__name__)

WIDTH, HEIGHT = 640, 360
FEATURE_HEIGHT, FEATURE_WIDTH = 82, 152
FEATURE_CHANNELS = (384, 768, 384)
FEATURE_NAMES = ("teacher", "student", "autoencoder")
PAD = 4
RESIZE_MODES = {"linear": cv2.INTER_LINEAR, "area": cv2.INTER_AREA}


def load_constants(path):
    with np.load(str(path)) as data:
        return {name: float(data[name]) for name in data.files}


def bgr_to_nv12(bgr, mode="original"):
    """640x360 BGR 帧转 NV12（Y + 交错 UV），返回一维 uint8。"""
    if mode == "i420":
        i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).reshape(-1)
        y_size = WIDTH * HEIGHT
        uv_size = y_size // 4
        u = i420[y_size : y_size + uv_size]
        v = i420[y_size + uv_size :]
        uv = np.empty(uv_size * 2, dtype=np.uint8)
        uv[0::2] = u
        uv[1::2] = v
        return np.concatenate((i420[:y_size], uv))

    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV)
    y = yuv[:, :, 0].reshape(-1)
    u = yuv[:, :, 1].reshape(HEIGHT // 2, 2, WIDTH // 2, 2).mean(axis=(1, 3))
    v = yuv[:, :, 2].reshape(HEIGHT // 2, 2, WIDTH // 2, 2).mean(axis=(1, 3))
    uv = np.empty((HEIGHT // 2, WIDTH), dtype=np.uint8)
    uv[:, 0::2] = u.astype(np.uint8)
    uv[:, 1::2] = v.astype(np.uint8)
    return np.concatenate((y, uv.reshape(-1)))


def feature_to_nchw(array, name, channels):
    """把 hbm_runtime 的输出整理成 (1, C, 82, 152)，兼容 NHWC 和对齐填充。"""
    if array.ndim != 4:
        raise ValueError(f"{name}: 输出必须是 4D，实际 {array.shape}")
    if array.dtype not in (np.float16, np.float32, np.float64):
        raise ValueError(
            f"{name}: 期望 float 输出，实际 {array.dtype}；"
            "hbm_runtime 若返回整型需要反量化，请先确认输出格式"
        )
    if (
        array.shape[1] == channels
        and array.shape[2] >= FEATURE_HEIGHT
        and array.shape[3] >= FEATURE_WIDTH
    ):
        return np.ascontiguousarray(
            array.astype(np.float32)[:, :channels, :FEATURE_HEIGHT, :FEATURE_WIDTH]
        )
    if (
        array.shape[3] == channels
        and array.shape[1] >= FEATURE_HEIGHT
        and array.shape[2] >= FEATURE_WIDTH
    ):
        return np.ascontiguousarray(
            array.astype(np.float32)[:, :FEATURE_HEIGHT, :FEATURE_WIDTH, :channels].transpose(0, 3, 1, 2)
        )
    raise ValueError(f"{name}: 输出形状异常 {array.shape}，无法判别 NCHW/NHWC")


def make_map(teacher, student, ae, constants):
    """三特征 -> 640x360 原始异常图。"""
    channels = teacher.shape[1]
    st = np.mean((teacher - student[:, :channels]) ** 2, axis=1)[0]
    stae = np.mean((ae - student[:, channels:]) ** 2, axis=1)[0]
    st = cv2.resize(np.pad(st, PAD), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    stae = cv2.resize(np.pad(stae, PAD), (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    st = 0.1 * (st - constants["qa_st"]) / (constants["qb_st"] - constants["qa_st"])
    stae = 0.1 * (stae - constants["qa_ae"]) / (constants["qb_ae"] - constants["qa_ae"])
    return 0.5 * (st + stae)


def raw_threshold(constants, score_threshold):
    return constants["image_threshold"] + (score_threshold - 0.5) * (
        constants["image_max"] - constants["image_min"]
    )


def to_score(raw_max, constants):
    span = constants["image_max"] - constants["image_min"]
    if span <= 0:
        return 0.0
    return float(
        np.clip((raw_max - constants["image_threshold"]) / span + 0.5, 0, 1)
    )


def apply_mask(anomaly_map, mask):
    """把四角和最外圈压到全图最低值，避免支架/边缘引发误报。"""
    height = int(mask.get("corner_height", 0))
    width = int(mask.get("corner_width", 0))
    border = int(mask.get("border", 0))
    if not (height and width or border):
        return anomaly_map
    out = anomaly_map.copy()
    floor = float(out.min())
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
    active = (anomaly_map > threshold).astype(np.uint8)
    if not np.any(active):
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(active, 8)
    if count <= 1:
        return None
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _ = stats[index]
    return [int(x), int(y), int(x + w), int(y + h)]


def draw_overlay(bgr, anomaly_map, score, threshold, raw_cut, box):
    overlay = bgr.copy()
    active = anomaly_map > raw_cut
    if np.any(active):
        peak = float(anomaly_map.max())
        intensity = np.clip((anomaly_map - raw_cut) / max(peak - raw_cut, 1e-6), 0, 1)
        heat = cv2.applyColorMap((intensity * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        blended = cv2.addWeighted(bgr, 0.45, heat, 0.55, 0)
        overlay[active] = blended[active]
        y, x = np.unravel_index(np.argmax(anomaly_map), anomaly_map.shape)
        cv2.circle(overlay, (int(x), int(y)), 9, (0, 0, 0), 4)
        cv2.circle(overlay, (int(x), int(y)), 9, (255, 255, 255), 2)
    if box:
        cv2.rectangle(overlay, (box[0], box[1]), (box[2], box[3]), (0, 255, 255), 2)
    status = "ANOMALY" if score > threshold else "NORMAL"
    cv2.putText(
        overlay,
        f"{status} score={score:.4f} th={threshold:.2f}",
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255) if score > threshold else (90, 200, 95),
        2,
    )
    return overlay


class EfficientADDetector:
    """一帧一结论的 BIN 检测器；相机只由该类持有。"""

    def __init__(self, config, root):
        model_cfg = config["model"]
        detect_cfg = config["detect"]
        self.config = config
        self.model_path = config.resolve(model_cfg["bin"])
        self.constants_path = config.resolve(model_cfg["constants"])
        self.threshold = float(detect_cfg.get("threshold", 0.55))
        self.resize_mode = detect_cfg.get("resize", "linear")
        self.nv12_mode = detect_cfg.get("nv12_mode", "original")
        self.mask = detect_cfg.get("mask", {})
        if self.resize_mode not in RESIZE_MODES:
            raise ValueError(f"unknown resize mode: {self.resize_mode}")
        self.model = None
        self.constants = None
        self.stream = None
        self.preset = None
        self.last_sequence = 0

    def open(self):
        import hbm_runtime

        self.model = hbm_runtime.HB_HBMRuntime(str(self.model_path))
        self.model_name = self.model.model_names[0]
        self.input_name = self.model.input_names[self.model_name][0]
        self.output_names = list(self.model.output_names[self.model_name])
        self.constants = load_constants(self.constants_path)
        self.stream, self.preset = app_config.open_camera(self.config)
        LOG.info(
            "EfficientAD 已就绪: model=%s outputs=%s threshold=%.3f preset=%s",
            self.model_path.name,
            self.output_names,
            self.threshold,
            self.preset,
        )

    def detect(self):
        if self.model is None or self.stream is None:
            raise RuntimeError("EfficientADDetector 未打开")
        sequence, jpeg = self.stream.next_frame(self.last_sequence, timeout=2)
        if jpeg is None:
            raise RuntimeError("相机没有输出 JPEG 帧")
        self.last_sequence = sequence

        prep_start = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("JPEG 解码失败")
        bgr = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=RESIZE_MODES[self.resize_mode])
        nv12 = bgr_to_nv12(bgr, self.nv12_mode)
        prep_ms = (time.perf_counter() - prep_start) * 1000

        infer_start = time.perf_counter()
        outputs = self.model.run({self.model_name: {self.input_name: nv12}})
        result = outputs[self.model_name]
        features = []
        for index, (name, channels) in enumerate(zip(FEATURE_NAMES, FEATURE_CHANNELS)):
            key = name if name in result else self.output_names[index]
            features.append(feature_to_nchw(np.asarray(result[key]), name, channels))
        infer_ms = (time.perf_counter() - infer_start) * 1000

        anomaly_map = apply_mask(make_map(*features, self.constants), self.mask)
        raw_cut = raw_threshold(self.constants, self.threshold)
        raw_max = float(anomaly_map.max())
        score = to_score(raw_max, self.constants)
        y, x = np.unravel_index(np.argmax(anomaly_map), anomaly_map.shape)
        return {
            "score": score,
            "threshold": self.threshold,
            "raw_max": raw_max,
            "anomaly_map": anomaly_map,
            "bgr": bgr,
            "jpeg": jpeg,
            "peak": (int(x), int(y)),
            "box": anomaly_box(anomaly_map, raw_cut),
            "raw_cut": raw_cut,
            "prep_ms": prep_ms,
            "infer_ms": infer_ms,
            "files": [],
        }

    def save_pending(self, result, pending_dir):
        pending_dir = Path(pending_dir)
        pending_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        jpeg_path = pending_dir / f"{stamp}.jpg"
        overlay_path = pending_dir / f"{stamp}_overlay.jpg"
        jpeg_path.write_bytes(result["jpeg"])
        overlay = draw_overlay(
            result["bgr"],
            result["anomaly_map"],
            result["score"],
            result["threshold"],
            result["raw_cut"],
            result["box"],
        )
        cv2.imwrite(str(overlay_path), overlay)
        result["files"] = [jpeg_path, overlay_path]
        LOG.info("异常待确认图片已保存: %s", jpeg_path)

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream = None
            LOG.info("相机已释放")


def archive_result(result, target_dir):
    """人工裁决后把待确认图片移动归档。"""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    moved = []
    for source in result.get("files", []):
        source = Path(source)
        if not source.exists():
            continue
        target = target_dir / source.name
        source.replace(target)
        moved.append(target)
    LOG.info("异常图片已归档到 %s（%d 个文件）", target_dir, len(moved))
    return moved
