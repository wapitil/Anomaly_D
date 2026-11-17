"""生产视觉链路使用的 OpenCV 相机适配器。

曝光/增益在开流前写死（common.camera.DEFAULT_CONTROLS）：自动曝光会随环境光
漂移，学习时的 normal bank 和检测时的画面亮度对不上，误报就来了。
"""

import logging

import cv2

from pipeline.camera import apply_controls

LOG = logging.getLogger("camera")

CAMERA_INDEX = 0
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
CAMERA_FPS = 60
CAMERA_FOURCC = "MJPG"


def configure_camera(cap):
    """配置训练和检测共同使用的相机模式。"""
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CAMERA_FOURCC))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)


def open_camera(index=CAMERA_INDEX):
    """打开生产相机：先写固定曝光，再按统一配置开流。

    参数必须在开流前写完：流跑起来后再改控制项，UVC 驱动会重置视频流。
    """
    written, issues = apply_controls(f"/dev/video{index}")
    if issues:
        LOG.warning("相机参数问题: %s", "；".join(issues))
    exposure = written.get("exposure_time_absolute")
    if exposure:
        LOG.info(
            "相机 %s 固定曝光: %sµs，gain=%s",
            index,
            exposure * 100,
            written.get("gain"),
        )
    else:
        LOG.warning("相机 %s 曝光未能确认固定，检测亮度可能漂移", index)

    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError("摄像头打开失败")
    configure_camera(cap)

    # 预热：头几帧常是废帧（曝光刚固定、驱动缓冲未满），读掉它们，
    # 调用方拿到的第一帧就是稳定画面。学习帧号和检测首拍都依赖这一点。
    for _ in range(5):
        cap.read()
    return cap
