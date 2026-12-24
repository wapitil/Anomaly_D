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


def create_bpu(model_path, backend="python", bpu_cores=None):
    if backend == "python":
        return EfficientADBpu(model_path, bpu_cores=bpu_cores)
    if backend == "cpp":
        if bpu_cores:
            raise ValueError("cpp 后端不支持 model.bpu_cores，请移除该配置")
        return EfficientADCpp(model_path)
    raise ValueError(f"未知 model.backend {backend!r}，仅支持 python 或 cpp")


class EfficientADCpp:
    """C++ Session 输出两路低分辨率距离图。"""

    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None

    def open(self):
        import importlib.machinery
        import importlib.util
        from pathlib import Path

        extension_dir = Path(__file__).resolve().parents[1] / "native" / "edgevision"
        try:
            spec = importlib.machinery.PathFinder.find_spec("edgevision", [str(extension_dir)])
            if spec is None or not isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
                raise ImportError(f"未找到当前 Python 可用的 edgevision 扩展，目录 {extension_dir}")
            edgevision = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(edgevision)
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                f"已选择 cpp 后端，但 edgevision 扩展不可用，请将匹配当前 Python 的扩展部署到 {extension_dir}"
            ) from exc
        try:
            model = edgevision.Session(str(self.model_path))
            if (model.width, model.height) != (WIDTH, HEIGHT):
                raise ValueError(f"模型输入必须为 {WIDTH}x{HEIGHT}")
        except Exception as exc:
            raise RuntimeError(f"cpp 后端初始化失败，模型 {self.model_path}，原因 {exc}") from exc
        self.model = model

    def infer(self, nv12):
        start = time.perf_counter()
        distances, _timing = self.model.efficientad(nv12, True)
        if (
            distances.shape != (2, FEATURE_HEIGHT, FEATURE_WIDTH)
            or distances.dtype != np.float32
            or not distances.flags.c_contiguous
        ):
            raise ValueError("edgevision 距离图必须为连续 float32 (2, 82, 152)")
        # infer_ms 包含输入复制、BPU、缓存同步与距离计算，沿用端到端计时口径。
        return distances, (time.perf_counter() - start) * 1000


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
                logger.warning("[BPU] 设置调度核心失败，使用默认调度：%s", exc)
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
