"""EdgeVision 推理与 NV12 打包。"""
import time

import cv2
import numpy as np

WIDTH, HEIGHT = 640, 360
FEATURE_HEIGHT, FEATURE_WIDTH = 82, 152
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
                f"edgevision 扩展不可用，请将匹配当前 Python 的扩展部署到 {extension_dir}"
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
