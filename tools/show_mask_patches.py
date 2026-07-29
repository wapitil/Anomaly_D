import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vision.bpu import IMAGE_HEIGHT, IMAGE_WIDTH
from vision.patchcore import (
    PATCH_COLUMNS,
    PATCH_ROWS,
    make_valid_patch_grid,
)


# 把每个 patch 是否保留直接画在原图上，绿色保留，红色丢弃。
def draw_patch_grid(image, valid_grid):
    result = image.copy()
    colors = np.zeros_like(image)

    for row in range(PATCH_ROWS):
        top = round(row * IMAGE_HEIGHT / PATCH_ROWS)
        bottom = round((row + 1) * IMAGE_HEIGHT / PATCH_ROWS)

        for column in range(PATCH_COLUMNS):
            left = round(column * IMAGE_WIDTH / PATCH_COLUMNS)
            right = round((column + 1) * IMAGE_WIDTH / PATCH_COLUMNS)
            color = (50, 180, 50) if valid_grid[row, column] else (40, 40, 220)
            colors[top:bottom, left:right] = color

    result = cv2.addWeighted(result, 0.65, colors, 0.35, 0)

    for column in range(PATCH_COLUMNS + 1):
        x = round(column * IMAGE_WIDTH / PATCH_COLUMNS)
        cv2.line(result, (x, 0), (x, IMAGE_HEIGHT - 1), (80, 80, 80), 1)
    for row in range(PATCH_ROWS + 1):
        y = round(row * IMAGE_HEIGHT / PATCH_ROWS)
        cv2.line(result, (0, y), (IMAGE_WIDTH - 1, y), (80, 80, 80), 1)

    return result


def main():
    sample_dir = PROJECT_ROOT / "camera/images/20260725_135355"
    image_path = sample_dir / "0001.jpg"
    mask_path = sample_dir / "masks/0001.png"
    output_dir = Path(__file__).resolve().parent / "output"
    output_path = output_dir / "mask_patches_0001.jpg"

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise RuntimeError("测试图片或 mask 读取失败")
    valid_grid = make_valid_patch_grid(mask)
    patch_fabric_ratio = cv2.resize(
        mask.astype(np.float32) / 255.0,
        (PATCH_COLUMNS, PATCH_ROWS),
        interpolation=cv2.INTER_AREA,
    )
    result = draw_patch_grid(image, valid_grid)

    output_dir.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), result):
        raise RuntimeError(f"结果保存失败: {output_path}")

    kept = int(valid_grid.sum())
    total = valid_grid.size
    print(f"保留 patch: {kept}/{total}")
    print(f"格子中的最低布面比例: {float(patch_fabric_ratio.min()):.2%}")
    print(f"结果已保存: {output_path}")


if __name__ == "__main__":
    main()
