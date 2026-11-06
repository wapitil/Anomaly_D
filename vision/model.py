import logging
import subprocess
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
MODELS_DIR = REPO_ROOT / "models"


def _find_model():
    """默认模型：优先生产那个 320 的；名字换了就用 models/ 下第一个 .bin。"""
    preferred = MODELS_DIR / "resnet18_180_320_featuremap_accuracy.bin"
    if preferred.is_file():
        return preferred
    candidates = sorted(MODELS_DIR.glob("*.bin")) if MODELS_DIR.is_dir() else []
    return candidates[0] if candidates else preferred


def _find_extractor():
    """提取器默认在 vision/ 下；挪到 models/ 也跟着走。"""
    for candidate in (
        PACKAGE_DIR / "hb_feature_extractor",
        MODELS_DIR / "hb_feature_extractor",
    ):
        if candidate.exists():
            return candidate
    return PACKAGE_DIR / "hb_feature_extractor"


DEFAULT_MODEL_PATH = _find_model()
DEFAULT_EXTRACTOR_PATH = _find_extractor()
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


def prep_frame(frame_bgr):
    """整帧缩放到模型输入尺寸 320x180，全部 patch 参与评分。

    布面分割已删除（历史方案见 backup/fabric_mask/）：毛边和背景在两趟
    学习里都会被采进 bank，当成正常学掉。
    """
    return cv2.resize(
        frame_bgr, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA
    )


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

        # subprocess 打开一个命令行窗口，启动C++ 进程
        #  "vision/hb_feature_extractor"
        # 执行特征提取器的命令，并传入模型所在的路径
        # 在这个子进程中可以写数据，读数据，读错误信息
        # 这里是把特征提取器加载到BPU硬件中，不需要重复加载
        self.process = subprocess.Popen(
            [str(self.extractor_path), str(self.model_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )  # 无限等待 等待 stdin 指令
        self._wait_for("PATCHCORE_READY", "启动")  # 确保子进程加载成功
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
            # 一次只允许处理一张图片
            if self.process is None:
                raise RuntimeError("BPU 提取器尚未启动")
            if self.process.poll() is not None:
                error = self.process.stderr.read().strip()
                raise RuntimeError(f"BPU 提取器已退出: {error}")

            name = f"{self.request_index:08d}"
            self.request_index += 1

            # 临时文件定义
            input_path = self.temporary_dir / f"{name}.input.bin"
            output_prefix = self.temporary_dir / name
            layer2_path = self.temporary_dir / f"{name}.layer2.bin"
            layer3_path = self.temporary_dir / f"{name}.layer3.bin"  # type: ignore

            # 把图片转换成float32 模型输入
            image_to_model_tensor(image_bgr).tofile(input_path)
            try:
                # 写入临时的 input.bin
                self.process.stdin.write(f"{input_path}\t{output_prefix}\n")

                # flush() 确保这行命令立即发送给 C++，不会留在Python 的输出缓冲区。
                # C++收到后，在cpp 中执行，读取input.bin 然后复制到bpu 调用hbDNNInfer()
                # 等待 BPU 完成,取出layer2 和 layer3 的输出tensor
                # 写入 layer2.bin 和 layer3.bin
                self.process.stdin.flush()

                self._wait_for("PATCHCORE_OK", "推理")  #   等待 C++ 完成

                # 使用python 读取这些 float32的数据 C++ 转 Python
                layer2 = np.fromfile(layer2_path, dtype=np.float32).reshape(
                    1, 128, 23, 40
                )
                layer3 = np.fromfile(layer3_path, dtype=np.float32).reshape(
                    1, 256, 12, 20
                )
                return layer2, layer3
            finally:
                # 删除掉这些临时文件
                for path in (input_path, layer2_path, layer3_path):
                    path.unlink(missing_ok=True)

    def close(self):
        process = self.process
        self.process = None
        if process is not None and process.poll() is None:
            process.stdin.write("QUIT\n")
            process.stdin.flush()
            process.wait()

        if self.temporary is not None:
            self.temporary.cleanup()
            self.temporary = None
            self.temporary_dir = None
