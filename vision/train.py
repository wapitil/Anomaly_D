import logging
import threading
import time
from pathlib import Path

import cv2

logger = logging.getLogger(__name__)


def configure_camera(cap):
    "配置摄像头参数"
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 60)


def open_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("摄像头打开失败")

    configure_camera(cap)
    return cap


class NormalSampleRecorder:
    def __init__(
        self,
        image_dir,
        target_count=100,
        sample_interval=0.2,
        output_size=(320, 180),
    ):
        self.image_dir = Path(image_dir)
        self.target_count = target_count
        self.sample_interval = sample_interval
        self.output_size = output_size
        self.is_recording = False
        self.saved_count = 0
        self._cap = None
        self._stop_event = threading.Event()  # 后台采图线程停止
        self._thread = None

    def prepare_learning(self):
        """清空上次学习图片，为本次正常样本采集准备目录。"""
        self.image_dir.mkdir(parents=True, exist_ok=True)
        for image_path in self.image_dir.glob("normal_*.png"):
            image_path.unlink()
        self.saved_count = 0
        logger.info("正常学习目录已准备: %s", self.image_dir)

    def start_recording(self):
        "到左限位时调用，打开摄像头，启动后台线程开始保存图片"
        if self.is_recording:
            logger.warning("正常样本正在保存，忽略重复开始")
            return

        if self.is_enough():
            logger.info("正常样本数量已足够，无需继续保存")
            return

        self._cap = open_camera()
        self._stop_event.clear()

        # 拍照是一个持续循环。如果直接在 main.py 里拍照，
        # main.py 就无法继续接收“右限位”事件，所以这里放到后台线程执行。
        self.is_recording = True
        self._thread = threading.Thread(target=self._record_loop, daemon=True)
        self._thread.start()

        logger.info("开始保存正常样本: %s", self.image_dir)

    def stop_recording(self):
        "到右限位时调用，停止后台线程，释放摄像头"
        if not self.is_recording:
            return

        # 给后台采图线程发送停止信号，然后等待它真正退出。
        # 这样可以避免线程还在读摄像头时就释放摄像头。
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

        if self._cap is not None:
            self._cap.release()
            self._cap = None

        self.is_recording = False
        logger.info(
            "停止保存正常样本: %s, 已保存 %d/%d",
            self.image_dir,
            self.saved_count,
            self.target_count,
        )

    def is_enough(self):
        return self.saved_count >= self.target_count

    def _record_loop(self):
        while not self._stop_event.is_set() and not self.is_enough():
            ok, frame = self._cap.read()
            if ok and frame is not None:
                self._save_frame(frame)
            else:
                logger.warning("camera frame read failed")

            time.sleep(self.sample_interval)

    def _save_frame(self, frame):
        image = cv2.resize(frame, self.output_size, interpolation=cv2.INTER_AREA)
        image_path = self.image_dir / ("normal_%03d.png" % self.saved_count)
        if not cv2.imwrite(str(image_path), image):
            raise RuntimeError(f"正常样本保存失败: {image_path}")
        self.saved_count += 1
        logger.info("captured %d/%d", self.saved_count, self.target_count)
