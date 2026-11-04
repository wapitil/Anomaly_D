import cv2
import numpy as np
import matplotlib.pyplot as plt


def inspect_roi(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"无法读取图片: {image_path}")
        return

    print(">>> 请用鼠标框选白斑区域，然后按空格或回车确认...")
    roi = cv2.selectROI("Select White Spot", img, False, False)
    cv2.destroyAllWindows()

    x, y, w, h = roi
    if w == 0 or h == 0:
        print("未选择区域")
        return

    # 截取选区
    roi_bgr = img[y : y + h, x : x + w]
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    # 1. 通道均值与极值
    b, g, r = cv2.split(roi_bgr)
    h_ch, s_ch, v_ch = cv2.split(roi_hsv)

    print("\n" + "=" * 50)
    print("【底层像素数据统计】")
    print(f"选区尺寸: 宽={w}, 高={h}, 总像素={w * h}")
    print("-" * 50)
    print(f"BGR 均值  -> B: {np.mean(b):.1f}, G: {np.mean(g):.1f}, R: {np.mean(r):.1f}")
    print(f"BGR 最大值 -> B: {np.max(b)}, G: {np.max(g)}, R: {np.max(r)}")
    print(
        f"灰度(亮度) -> 均值: {np.mean(roi_gray):.1f}, 最小: {np.min(roi_gray)}, 最大: {np.max(roi_gray)}"
    )
    print(
        f"分位数统计 -> 25%: {np.percentile(roi_gray, 25):.1f}, 中位数: {np.median(roi_gray):.1f}, 75%: {np.percentile(roi_gray, 75):.1f}"
    )
    print(
        f"HSV 均值  -> H(色调): {np.mean(h_ch):.1f}, S(饱和度): {np.mean(s_ch):.1f}, V(明度): {np.mean(v_ch):.1f}"
    )
    print("=" * 50)

    # 2. 画出中心水平横截面的亮度曲线（看边缘是突变还是渐变）
    mid_row = h // 2
    profile = roi_gray[mid_row, :]

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB))
    plt.axhline(mid_row, color="r", linestyle="--", label="Profile Line")
    plt.title("ROI Image")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(profile, "b.-")
    plt.title(f"Horizontal Profile (Row {mid_row})")
    plt.xlabel("Pixel X")
    plt.ylabel("Gray Value")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 填入包含白斑的图片路径
    inspect_roi("image_3.png")
