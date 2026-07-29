import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vision.fabric import find_fabric_mask, make_output_pair


def make_comparison(image, mask, fabric_points):
    result = image.copy()
    green = result.copy()
    green[mask > 0] = (40, 210, 40)
    result = cv2.addWeighted(result, 0.66, green, 0.34, 0)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, (0, 0, 255), 2)

    for point in fabric_points:
        cv2.drawMarker(result, point, (0, 255, 255), cv2.MARKER_CROSS, 18, 2)

    comparison = np.hstack((image, result))
    cv2.putText(
        comparison, "INPUT", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
    )
    cv2.putText(
        comparison,
        "RESULT",
        (image.shape[1] + 20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
    )
    return comparison


def main():
    # 手动测试只修改这里。
    input_path = Path("camera/images/20260724_162626/0010.jpg")
    output_dir = Path("camera/result/fabric_compare")
    fabric_points = [(1500, 500)]
    color_threshold = 24
    safety_margin = 2

    image = cv2.imread(str(input_path))
    if image is None:
        raise SystemExit(f"无法读取图片: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    mask, mode, fabric_ratio, border_ratio = find_fabric_mask(
        image,
        fabric_points,
        color_threshold,
        safety_margin=safety_margin,
    )
    if mask is None:
        mask = np.full((180, 320), 255, dtype=np.uint8)

    mask_path = output_dir / "fabric_mask.png"
    comparison_path = output_dir / "comparison.jpg"
    model_path = output_dir / "model_input.jpg"
    model_mask_path = output_dir / "model_input_mask.png"
    cv2.imwrite(str(mask_path), mask)
    full_mask = cv2.resize(
        mask,
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    cv2.imwrite(str(comparison_path), make_comparison(image, full_mask, fabric_points))
    model_image, model_mask = make_output_pair(image, mask)
    cv2.imwrite(str(model_path), model_image)
    cv2.imwrite(str(model_mask_path), model_mask)

    print(
        f"判断: {mode}, 布面={fabric_ratio:.1%}, 四周布面={border_ratio:.1%}"
    )
    print(f"mask: {mask_path}")
    print(f"对比图: {comparison_path}")
    print(f"320x180 输入图: {model_path}")
    print(f"320x180 有效区域: {model_mask_path}")


if __name__ == "__main__":
    main()
