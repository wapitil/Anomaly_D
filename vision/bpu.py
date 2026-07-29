import logging
import subprocess
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models/resnet18_180_320_featuremap_accuracy.bin"
DEFAULT_EXTRACTOR_PATH = PROJECT_ROOT / "vision/hb_feature_extractor"
IMAGE_WIDTH = 320
IMAGE_HEIGHT = 180
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def image_to_model_tensor(image_bgr):
    expected_shape = (IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    if image_bgr.shape != expected_shape:
        raise ValueError(f"模型输入 shape 不对: {image_bgr.shape}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    tensor = image_rgb.astype(np.float32) / 255.0
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
    tensor = tensor.transpose(2, 0, 1)[None]
    return np.ascontiguousarray(tensor, dtype=np.float32)


class BpuFeatureExtractor:
    """Run sequential inference through one long-lived BPU model process."""

    def __init__(
        self, model_path=DEFAULT_MODEL_PATH, extractor_path=DEFAULT_EXTRACTOR_PATH
    ):
        self.model_path = Path(model_path)
        self.extractor_path = Path(extractor_path)
        self.process = None
        self.temporary = None
        self.temporary_dir = None
        self.request_index = 0
        self.lock = threading.Lock()

    def start(self):
        if self.process is not None:
            return
        if not self.model_path.is_file():
            raise RuntimeError(f"没有找到模型: {self.model_path}")
        if not self.extractor_path.is_file():
            raise RuntimeError(
                f"没有找到 BPU 提取器: {self.extractor_path}\n"
                "请先运行: bash vision/build_extractor.sh"
            )

        self.temporary = tempfile.TemporaryDirectory(prefix="patchcore_bpu_")
        self.temporary_dir = Path(self.temporary.name)
        self.process = subprocess.Popen(
            [str(self.extractor_path), str(self.model_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        try:
            self._wait_for("PATCHCORE_READY", "启动")
        except Exception:
            self.close(force=True)
            raise
        logger.info("BPU 模型已常驻: %s", self.model_path)

    def _wait_for(self, expected, action):
        while True:
            line = self.process.stdout.readline()
            if line == "":
                error = self.process.stderr.read().strip()
                raise RuntimeError(f"BPU 提取器{action}失败: {error}".strip())
            if line.strip() == expected:
                return

    def extract(self, image_bgr):
        with self.lock:
            if self.process is None:
                raise RuntimeError("BPU 提取器尚未启动")
            if self.process.poll() is not None:
                error = self.process.stderr.read().strip()
                raise RuntimeError(f"BPU 提取器已退出: {error}")

            name = f"{self.request_index:08d}"
            self.request_index += 1
            input_path = self.temporary_dir / f"{name}.input.bin"
            output_prefix = self.temporary_dir / name
            layer2_path = self.temporary_dir / f"{name}.layer2.bin"
            layer3_path = self.temporary_dir / f"{name}.layer3.bin"

            image_to_model_tensor(image_bgr).tofile(input_path)
            try:
                self.process.stdin.write(f"{input_path}\t{output_prefix}\n")
                self.process.stdin.flush()
                self._wait_for("PATCHCORE_OK", "推理")
                layer2 = np.fromfile(layer2_path, dtype=np.float32).reshape(
                    1, 128, 23, 40
                )
                layer3 = np.fromfile(layer3_path, dtype=np.float32).reshape(
                    1, 256, 12, 20
                )
                return layer2, layer3
            finally:
                for path in (input_path, layer2_path, layer3_path):
                    path.unlink(missing_ok=True)

    def close(self, force=False):
        process = self.process
        self.process = None
        if process is not None and process.poll() is None:
            if not force:
                try:
                    process.stdin.write("QUIT\n")
                    process.stdin.flush()
                    process.wait(timeout=3)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    process.terminate()
            else:
                process.terminate()
            if process.poll() is None:
                process.kill()
            process.wait()

        if self.temporary is not None:
            self.temporary.cleanup()
            self.temporary = None
            self.temporary_dir = None
