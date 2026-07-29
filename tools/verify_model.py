import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vision.bpu import BpuFeatureExtractor


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape != (180, 320, 3):
        raise RuntimeError(f"测试图片必须是 320x180: {path}")
    return image


def maximum_difference(first, second):
    return float(np.max(np.abs(first - second)))


def main():
    sample_dir = PROJECT_ROOT / "camera/images/20260725_135355"
    images = [
        read_image(sample_dir / "0001.jpg"),
        read_image(sample_dir / "0031.jpg"),
        read_image(sample_dir / "0001.jpg"),
    ]

    extractor = BpuFeatureExtractor()
    extractor.start()
    try:
        feature_maps = [extractor.extract(image) for image in images]
    finally:
        extractor.close()

    first_layer2, first_layer3 = feature_maps[0]
    other_layer2, other_layer3 = feature_maps[1]
    repeat_layer2, repeat_layer3 = feature_maps[2]
    differences = (
        maximum_difference(first_layer2, other_layer2),
        maximum_difference(first_layer3, other_layer3),
        maximum_difference(first_layer2, repeat_layer2),
        maximum_difference(first_layer3, repeat_layer3),
    )

    print("连续推理顺序: 0001.jpg -> 0031.jpg -> 0001.jpg")
    print(f"不同图片 layer2 最大差值: {differences[0]:.8f}")
    print(f"不同图片 layer3 最大差值: {differences[1]:.8f}")
    print(f"相同图片 layer2 最大差值: {differences[2]:.8f}")
    print(f"相同图片 layer3 最大差值: {differences[3]:.8f}")

    if differences[0] == 0 or differences[1] == 0:
        raise RuntimeError("不同图片得到了相同特征，连续推理不正确")
    if differences[2] > 1e-6 or differences[3] > 1e-6:
        raise RuntimeError("同一张图片重复推理的结果不一致")
    print("检查通过：不同图片特征不同，同一图片重复结果一致")


if __name__ == "__main__":
    main()
