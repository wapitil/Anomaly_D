"""BPU 驱动：hbm_runtime 封装 + NV12 打包 / 三特征输出整理。

依赖方向：只被上层 import，本模块不含业务逻辑。
hbm_runtime 延迟导入，PC 上可做语法检查，板端生产时才加载。
"""

import logging
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)

WIDTH, HEIGHT = 640, 360
FEATURE_HEIGHT, FEATURE_WIDTH = 82, 152
FEATURE_CHANNELS = (384, 768, 384)
FEATURE_NAMES = ("teacher", "student", "autoencoder")
RESIZE_MODES = {"linear": cv2.INTER_LINEAR, "area": cv2.INTER_AREA}


def bgr_to_nv12(bgr, mode="original"):
    """640x360 BGR 帧转 NV12（Y + 交错 UV），返回一维 uint8。

    original: OpenCV YUV 后对 2x2 色度块求平均（板端验证过的默认路径）；
    i420:     走 OpenCV I420 的 C 实现（速度更快，色度取样略不同）。
    """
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


def read_feature(array, name, channels):
    """把 hbm_runtime 的单个输出整理成 (1, C, 82, 152) float32。

    自适应 NCHW / NHWC 和 BPU 对齐填充；整型输出（量化未反量化）直接报错，
    提示确认量化格式而不是悄悄算出错误分数。
    """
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
            array.astype(np.float32)[
                :, :FEATURE_HEIGHT, :FEATURE_WIDTH, :channels
            ].transpose(0, 3, 1, 2)
        )
    raise ValueError(f"{name}: 输出形状异常 {array.shape}，无法判别 NCHW/NHWC")


class EfficientADBpu:
    """单个 EfficientAD 三特征 BIN 的推理会话。"""

    def __init__(self, model_path, bpu_cores=None):
        self.model_path = model_path
        self.bpu_cores = list(bpu_cores) if bpu_cores else None
        self.model = None
        self.model_name = None
        self.input_name = None
        self.output_names = None

    def open(self):
        import hbm_runtime

        self.model = hbm_runtime.HB_HBMRuntime(str(self.model_path))
        self.model_name = self.model.model_names[0]
        self.input_name = self.model.input_names[self.model_name][0]
        self.output_names = list(self.model.output_names[self.model_name])
        if self.bpu_cores:
            try:
                self.model.set_scheduling_params(
                    bpu_cores={self.model_name: self.bpu_cores}
                )
                logger.debug("BPU 调度核心: %s", self.bpu_cores)
            except Exception as exc:
                logger.warning("设置 BPU 调度核心失败，按运行时默认调度: %s", exc)
        logger.debug("BPU 模型已加载: %s 输出=%s", self.model_path.name, self.output_names)

    def infer(self, nv12):
        """packed NV12 → [teacher, student, autoencoder] 三个 (1, C, 82, 152)。"""
        start = time.perf_counter()
        outputs = self.model.run({self.model_name: {self.input_name: nv12}})
        result = outputs[self.model_name]
        features = []
        for index, (name, channels) in enumerate(zip(FEATURE_NAMES, FEATURE_CHANNELS)):
            key = name if name in result else self.output_names[index]
            features.append(read_feature(np.asarray(result[key]), name, channels))
        return features, (time.perf_counter() - start) * 1000
