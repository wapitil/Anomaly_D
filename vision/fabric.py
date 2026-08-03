import cv2
import numpy as np

DEFAULT_FABRIC_POINTS = ((480, 540), (960, 540), (1440, 540))
DEFAULT_COLOR_THRESHOLD = 24
MODEL_MEAN_BGR = np.array([104, 116, 124], dtype=np.uint8)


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


def select_consistent_samples(lab_image, points, color_threshold):
    colors = sample_lab_colors(lab_image, points)
    if len(colors) < 3:
        return list(points), colors

    differences = colors[:, None, :] - colors[None, :, :]
    distances = np.linalg.norm(differences, axis=2)
    distances[np.diag_indices_from(distances)] = np.inf
    first, second = np.unravel_index(np.argmin(distances), distances.shape)

    consistency_limit = max(8.0, color_threshold * 0.75)
    selected = []
    for index, color in enumerate(colors):
        distance = min(
            np.linalg.norm(color - colors[first]),
            np.linalg.norm(color - colors[second]),
        )
        if index in (first, second) or distance <= consistency_limit:
            selected.append(index)

    return [points[index] for index in selected], colors[selected]


def sample_fabric_colors(image, fabric_points, detection_size=(320, 180)):
    small = cv2.resize(image, detection_size, interpolation=cv2.INTER_AREA)
    small_points = scale_fabric_points(image.shape, fabric_points, detection_size)
    lab_image = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    return sample_lab_colors(lab_image, small_points)


def choose_fabric_reference_colors(color_samples, color_threshold):
    colors = np.asarray(color_samples, dtype=np.float32).reshape(-1, 3)
    differences = colors[:, None, :] - colors[None, :, :]
    distances = np.linalg.norm(differences, axis=2)
    consistency_limit = max(8.0, color_threshold * 0.75)
    neighbor_counts = np.sum(distances <= consistency_limit, axis=1)
    center_index = int(np.argmax(neighbor_counts))
    cluster = colors[distances[center_index] <= consistency_limit]
    return np.median(cluster, axis=0, keepdims=True).astype(np.float32)


def make_color_mask(lab_image, sample_colors, threshold):
    lab = lab_image.astype(np.float32)
    nearest_squared = np.full(lab.shape[:2], np.inf, dtype=np.float32)

    for color in sample_colors:
        difference = lab - color
        distance_squared = np.sum(difference * difference, axis=2)
        nearest_squared = np.minimum(nearest_squared, distance_squared)

    return (nearest_squared <= threshold * threshold).astype(np.uint8) * 255


def scale_fabric_points(image_shape, fabric_points, detection_size):
    height, width = image_shape[:2]
    detect_width, detect_height = detection_size
    points = []

    for x, y in fabric_points:
        small_x = round(x * detect_width / width)
        small_y = round(y * detect_height / height)
        small_x = min(detect_width - 1, max(0, small_x))
        small_y = min(detect_height - 1, max(0, small_y))
        points.append((small_x, small_y))

    return points


def estimate_color_threshold(
    image,
    fabric_points,
    detection_size=(320, 180),
    percentile=99.5,
    margin=2.0,
):
    small = cv2.resize(image, detection_size, interpolation=cv2.INTER_AREA)
    small_points = scale_fabric_points(image.shape, fabric_points, detection_size)
    lab_image = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    _, sample_colors = select_consistent_samples(
        lab_image,
        small_points,
        DEFAULT_COLOR_THRESHOLD,
    )

    lab = lab_image.astype(np.float32)
    nearest_squared = np.full(lab.shape[:2], np.inf, dtype=np.float32)
    for color in sample_colors:
        difference = lab - color
        nearest_squared = np.minimum(
            nearest_squared,
            np.sum(difference * difference, axis=2),
        )

    distances = np.sqrt(nearest_squared)
    threshold = float(np.percentile(distances, percentile) + margin)
    return min(80.0, max(8.0, threshold))


def clean_mask(mask):
    # 删除小白点
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    # 填补小黑点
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


def keep_fabric_area(mask, points, minimum_area=40):
    active_points = [(x, y) for x, y in points if mask[y, x] > 0]
    if active_points:
        return keep_sampled_area(mask, active_points, minimum_area), active_points

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if component_count <= 1:
        raise ValueError("没有找到布面颜色区域")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[largest, cv2.CC_STAT_AREA] < minimum_area:
        raise ValueError("没有找到足够大的布面颜色区域")
    return (labels == largest).astype(np.uint8) * 255, []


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


def straighten_edge(mask, fabric_points, safety_margin=0):

    # 在mask=255的区域找轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    # 从 mask 中找到最大 mask获取 长 宽
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    height, width = mask.shape
    margin = 2

    # 上下左右需要离边界 2 像素
    inside_image = (
        (contour[:, 0] >= margin)  # x 坐标
        & (contour[:, 0] < width - margin)  # 右边界
        & (contour[:, 1] >= margin)  # y 坐标
        & (contour[:, 1] < height - margin)  # 下边界
    )

    # 如果边缘非常平滑，这里提取的点就会很多
    edge_points = contour[inside_image].astype(np.float32)
    if len(edge_points) < 8:
        return None

    # 用边缘点去拟合一条直线
    vx, vy, x0, y0 = cv2.fitLine(edge_points, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
    normal_x = -vy
    normal_y = vx

    # 布面采样点所在的那一侧作为保留区域 (保险)
    sample_sides = [(x - x0) * normal_x + (y - y0) * normal_y for x, y in fabric_points]
    keep_sign = 1 if np.median(sample_sides) >= 0 else -1

    # 把拟合线平移到布面最内侧，避免直线重新包含锯齿外的背景。
    edge_sides = (
        (edge_points[:, 0] - x0) * normal_x
        + (edge_points[:, 1] - y0) * normal_y
    ) * keep_sign
    inward_offset = float(np.max(edge_sides)) + safety_margin

    yy, xx = np.ogrid[:height, :width]
    sides = (xx - x0) * normal_x + (yy - y0) * normal_y
    return (sides * keep_sign >= inward_offset).astype(np.uint8) * 255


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


def find_fabric_mask(
    image,
    fabric_points,
    color_threshold,
    detection_size=(320, 180),
    safety_margin=0,
    reference_colors=None,
):
    """
    fabric_points: 人为指定的布面取样点
    直接在 320*180 的图像上进行分割

    """
    # 等比例缩小图片
    small = cv2.resize(image, detection_size, interpolation=cv2.INTER_AREA)

    # 转换采样点的坐标
    small_points = scale_fabric_points(image.shape, fabric_points, detection_size)

    # 使用LAB色彩空间做颜色分割
    lab_image = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)

    # 选取采样点附近的小区域作为标准布面颜色
    if reference_colors is None:
        active_points, sample_colors = select_consistent_samples(
            lab_image,
            small_points,
            color_threshold,
        )
    else:
        current_colors = sample_lab_colors(lab_image, small_points)
        references = np.asarray(reference_colors, dtype=np.float32).reshape(-1, 3)
        reference_distances = np.min(
            np.linalg.norm(
                current_colors[:, None, :] - references[None, :, :],
                axis=2,
            ),
            axis=1,
        )
        anchor = int(np.argmin(reference_distances))
        consistency_limit = max(8.0, color_threshold * 0.75)
        selected = np.linalg.norm(current_colors - current_colors[anchor], axis=1)
        selected = np.flatnonzero(selected <= consistency_limit)
        active_points = [small_points[index] for index in selected]
        sample_colors = current_colors[selected]

    # 使用平方距离直接和color_threshold的平方做比较
    mask = make_color_mask(lab_image, sample_colors, color_threshold)

    # 这里进行一些形态学的简单处理
    mask = clean_mask(mask)

    # 只保留与取样点在同一区域的mask=255的区域
    mask, active_points = keep_fabric_area(mask, active_points)

    # 比较保留区域和整体像素的比例
    fabric_ratio, border_ratio = measure_fabric(mask)
    if fabric_ratio >= 0.99 and border_ratio >= 0.99:
        return small, None, "全布", fabric_ratio, border_ratio

    # 把 杂乱的 mask 转换成直线分割的mask
    line_points = active_points
    if not line_points:
        yy, xx = np.where(mask > 0)
        line_points = [(int(np.median(xx)), int(np.median(yy)))]
    straight_mask = straighten_edge(mask, line_points, safety_margin)

    if straight_mask is not None:
        return small, straight_mask, "直线边界", fabric_ratio, border_ratio

    return (
        small,
        shrink_color_mask(mask, safety_margin),
        "颜色边界",
        fabric_ratio,
        border_ratio,
    )


def fit_mask_edge(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    height, width = mask.shape
    internal = contour[
        (contour[:, 0] >= 2)
        & (contour[:, 0] < width - 2)
        & (contour[:, 1] >= 2)
        & (contour[:, 1] < height - 2)
    ].astype(np.float32)
    if len(internal) < 8:
        return None

    vx, vy, x0, y0 = cv2.fitLine(
        internal,
        cv2.DIST_HUBER,
        0,
        0.01,
        0.01,
    ).flatten()
    normal_x = -vy
    normal_y = vx
    residuals = np.abs(
        (internal[:, 0] - x0) * normal_x
        + (internal[:, 1] - y0) * normal_y
    )
    if np.percentile(residuals, 90) > 3.0:
        return None
    return normal_x, normal_y, x0, y0


def make_context_image(image, fabric_mask, context_width=128):
    result = np.empty_like(image)
    result[:] = MODEL_MEAN_BGR
    result[fabric_mask > 0] = image[fabric_mask > 0]

    outside = fabric_mask == 0
    if not np.any(outside):
        return image

    outside_distance = cv2.distanceTransform(
        outside.astype(np.uint8),
        cv2.DIST_L2,
        5,
    )
    context_band = outside & (outside_distance <= context_width)
    edge = fit_mask_edge(fabric_mask)

    if edge is not None:
        normal_x, normal_y, x0, y0 = edge
        yy, xx = np.indices(fabric_mask.shape, dtype=np.float32)
        signed = (xx - x0) * normal_x + (yy - y0) * normal_y
        source_x = np.rint(xx - 2.0 * signed * normal_x).astype(np.int32)
        source_y = np.rint(yy - 2.0 * signed * normal_y).astype(np.int32)
        source_x = np.clip(source_x, 0, image.shape[1] - 1)
        source_y = np.clip(source_y, 0, image.shape[0] - 1)
        mirrored = image[source_y, source_x]
        source_is_fabric = fabric_mask[source_y, source_x] > 0
        use_mirror = context_band & source_is_fabric
        result[use_mirror] = mirrored[use_mirror]
        context_band &= ~use_mirror

    if np.any(context_band):
        inpaint_mask = outside.astype(np.uint8) * 255
        repaired = cv2.inpaint(image, inpaint_mask, 5, cv2.INPAINT_TELEA)
        result[context_band] = repaired[context_band]

    return result


def make_output_pair(image, fabric_mask=None):
    if fabric_mask is None:
        fabric_mask = np.full(
            image.shape[:2],
            255,
            dtype=np.uint8,
        )
        return image, fabric_mask

    return make_context_image(image, fabric_mask), fabric_mask


def prepare_camera_jpeg(
    jpeg_bytes,
    check_fabric,
    fabric_points,
    color_threshold,
    output_size=(320, 180),
    jpeg_quality=95,
    safety_margin=0,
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
        small, fabric_mask, mode, fabric_ratio, border_ratio = find_fabric_mask(
            image,
            fabric_points,
            color_threshold,
            detection_size=output_size,
            safety_margin=safety_margin,
        )
    else:
        small = cv2.resize(image, output_size, interpolation=cv2.INTER_AREA)

    output_image = small
    if fabric_mask is None:
        output_mask = np.full(small.shape[:2], 255, dtype=np.uint8)
    else:
        output_mask = fabric_mask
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
