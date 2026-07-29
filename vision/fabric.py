import cv2
import numpy as np


def sample_lab_colors(lab_image, points, radius=2):
    height, width = lab_image.shape[:2]
    colors = []

    for x, y in points:
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"取样点 ({x}, {y}) 超出图片范围 {width}x{height}")

        x0 = max(0, x - radius)
        x1 = min(width, x + radius + 1)
        y0 = max(0, y - radius)
        y1 = min(height, y + radius + 1)
        patch = lab_image[y0:y1, x0:x1]
        colors.append(np.median(patch.reshape(-1, 3), axis=0))

    return np.asarray(colors, dtype=np.float32)


def make_color_mask(lab_image, sample_colors, threshold):
    lab = lab_image.astype(np.float32)
    nearest_squared = np.full(lab.shape[:2], np.inf, dtype=np.float32)

    for color in sample_colors:
        difference = lab - color
        distance_squared = np.sum(difference * difference, axis=2)
        nearest_squared = np.minimum(nearest_squared, distance_squared)

    return (nearest_squared <= threshold * threshold).astype(np.uint8) * 255


def clean_mask(mask):
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)


def keep_sampled_area(mask, points, minimum_area=40):
    selected = np.zeros_like(mask)

    for point in points:
        x, y = point
        if mask[y, x] == 0:
            continue

        filled = mask.copy()
        cv2.floodFill(filled, None, point, 128)
        selected[filled == 128] = 255

    if cv2.countNonZero(selected) < minimum_area:
        raise ValueError("取样点附近没有找到足够大的布面区域")

    return selected


def measure_fabric(mask, border_width=2):
    fabric_ratio = cv2.countNonZero(mask) / mask.size
    border = np.concatenate(
        (
            mask[:border_width].ravel(),
            mask[-border_width:].ravel(),
            mask[:, :border_width].ravel(),
            mask[:, -border_width:].ravel(),
        )
    )
    border_ratio = cv2.countNonZero(border) / border.size
    return fabric_ratio, border_ratio


def straighten_edge(mask, fabric_points, safety_margin=2):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("没有找到可拟合的布面轮廓")

    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    height, width = mask.shape
    margin = 2

    inside_image = (
        (contour[:, 0] >= margin)
        & (contour[:, 0] < width - margin)
        & (contour[:, 1] >= margin)
        & (contour[:, 1] < height - margin)
    )
    edge_points = contour[inside_image].astype(np.float32)
    if len(edge_points) < 8:
        raise ValueError("内部轮廓点太少，无法拟合直线")

    vx, vy, x0, y0 = cv2.fitLine(
        edge_points, cv2.DIST_HUBER, 0, 0.01, 0.01
    ).flatten()
    normal_x = -vy
    normal_y = vx

    sample_sides = [
        (x - x0) * normal_x + (y - y0) * normal_y for x, y in fabric_points
    ]
    keep_sign = 1 if np.median(sample_sides) >= 0 else -1

    yy, xx = np.ogrid[:height, :width]
    sides = (xx - x0) * normal_x + (yy - y0) * normal_y
    return (sides * keep_sign >= safety_margin).astype(np.uint8) * 255


def shrink_color_mask(mask, safety_margin):
    if safety_margin <= 0:
        return mask

    kernel_size = safety_margin * 2 + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    padded = cv2.copyMakeBorder(
        mask,
        safety_margin,
        safety_margin,
        safety_margin,
        safety_margin,
        cv2.BORDER_CONSTANT,
        value=255,
    )
    shrunk = cv2.erode(padded, kernel)
    return shrunk[
        safety_margin:-safety_margin,
        safety_margin:-safety_margin,
    ]


# 在最终的 320x180 尺寸上判断整张布面或任意方向的布边。
def find_fabric_mask(
    image,
    fabric_points,
    color_threshold,
    detection_size=(320, 180),
    safety_margin=2,
):
    height, width = image.shape[:2]
    detect_width, detect_height = detection_size
    small = cv2.resize(image, detection_size, interpolation=cv2.INTER_AREA)
    small_points = []

    for x, y in fabric_points:
        small_x = round(x * detect_width / width)
        small_y = round(y * detect_height / height)
        small_x = min(detect_width - 1, max(0, small_x))
        small_y = min(detect_height - 1, max(0, small_y))
        small_points.append((small_x, small_y))

    lab_image = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    sample_colors = sample_lab_colors(lab_image, small_points)
    mask = make_color_mask(lab_image, sample_colors, color_threshold)
    mask = clean_mask(mask)
    mask = keep_sampled_area(mask, small_points)

    fabric_ratio, border_ratio = measure_fabric(mask)
    if fabric_ratio >= 0.99 and border_ratio >= 0.99:
        return None, "全布", fabric_ratio, border_ratio

    try:
        straight_mask = straighten_edge(mask, small_points, safety_margin)
        return straight_mask, "直线边界", fabric_ratio, border_ratio
    except ValueError:
        return (
            shrink_color_mask(mask, safety_margin),
            "颜色边界",
            fabric_ratio,
            border_ratio,
        )


# 把图像和有效区域 mask 一起等比例缩小。
def make_output_pair(image, fabric_mask=None, output_size=(320, 180)):
    resized = cv2.resize(
        image,
        output_size,
        interpolation=cv2.INTER_AREA,
    )

    if fabric_mask is None:
        resized_mask = np.full(
            (output_size[1], output_size[0]),
            255,
            dtype=np.uint8,
        )
    else:
        resized_mask = cv2.resize(
            fabric_mask,
            output_size,
            interpolation=cv2.INTER_NEAREST,
        )

    resized[resized_mask == 0] = 0
    return resized, resized_mask


def prepare_camera_jpeg(
    jpeg_bytes,
    check_fabric,
    fabric_points,
    color_threshold,
    output_size=(320, 180),
    jpeg_quality=95,
    safety_margin=2,
):
    encoded = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("相机 JPEG 解码失败")

    fabric_mask = None
    mode = "中间全布"
    fabric_ratio = 1.0
    border_ratio = 1.0

    if check_fabric:
        fabric_mask, mode, fabric_ratio, border_ratio = find_fabric_mask(
            image,
            fabric_points,
            color_threshold,
            safety_margin=safety_margin,
        )

    output_image, output_mask = make_output_pair(image, fabric_mask, output_size)
    image_ok, encoded_image = cv2.imencode(
        ".jpg",
        output_image,
        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
    )
    mask_ok, encoded_mask = cv2.imencode(".png", output_mask)

    if not image_ok:
        raise ValueError("处理结果 JPEG 编码失败")
    if not mask_ok:
        raise ValueError("有效区域 mask 编码失败")

    return (
        encoded_image.tobytes(),
        encoded_mask.tobytes(),
        mode,
        fabric_ratio,
        border_ratio,
    )


def warm_up_opencv():
    image = np.zeros((180, 320, 3), dtype=np.uint8)
    mask = np.full((180, 320), 255, dtype=np.uint8)
    cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    clean_mask(mask)
    make_output_pair(image, mask)
    cv2.imencode(".jpg", image)
    cv2.imencode(".png", mask)
