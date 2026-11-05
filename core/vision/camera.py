"""生产视觉链路使用的 OpenCV 相机适配器。"""

import cv2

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
    """打开生产相机并应用统一配置。"""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError("摄像头打开失败")
    configure_camera(cap)
    return cap
