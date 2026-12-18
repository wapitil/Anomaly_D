"""EfficientAD 检测器：组合 BPU 驱动、相机和 CPU 后处理。

一帧一结论：相机帧 → 640x360 NV12 → BIN 三特征 → 异常图/分数。
推理与后处理实现在 device.device_bpu 和 task_detection，
本类只做装配、时序和留证调用；相机只由该类持有。

流水线模式（detect.pipeline = true）：前处理 / BPU / 后处理三段由独立
线程重叠执行，单帧吞吐从三段相加降为最慢一段；detect() 每次返回下一帧
的完整结论，语义与串行模式一致。detect.pipeline = false 时走串行路径。
"""

import logging
from datetime import datetime, timezone
import queue
import threading
import time

import cv2
import numpy as np

from device.device_bpu import RESIZE_MODES, EfficientADBpu, bgr_to_nv12
from device.device_camera import open_camera
from task_detection import archive
from task_detection.postprocess import (
    HEIGHT,
    WIDTH,
    anomaly_box,
    apply_mask,
    is_bright_spot,
    load_constants,
    make_map,
    raw_threshold,
    to_score,
)

logger = logging.getLogger(__name__)


class EfficientADDetector:
    """一帧一结论的 BIN 检测器；相机只由该类持有。"""

    def __init__(self, config, root):
        model_cfg = config["model"]
        detect_cfg = config["detect"]
        self.config = config
        self.model_path = config.resolve(model_cfg["bin"])
        self.constants_path = config.resolve(model_cfg["constants"])
        self.threshold = float(detect_cfg.get("threshold", 0.55))
        self.resize_mode = detect_cfg.get("resize", "linear")
        self.nv12_mode = detect_cfg.get("nv12_mode", "original")
        self.mask = detect_cfg.get("mask", {})
        bright_cfg = detect_cfg.get("bright_spot", {})
        self.bright_delta = float(bright_cfg.get("delta", 0))
        self.bright_radius = int(bright_cfg.get("radius", 5))
        self.pipeline_enabled = bool(detect_cfg.get("pipeline", False))
        self.bpu_cores = model_cfg.get("bpu_cores")
        if self.resize_mode not in RESIZE_MODES:
            raise ValueError(f"unknown resize mode: {self.resize_mode}")
        self.bpu = None
        self.constants = None
        self.stream = None
        self.last_sequence = 0
        self._pipeline = None

    def open(self):
        self.bpu = EfficientADBpu(self.model_path, bpu_cores=self.bpu_cores)
        self.bpu.open()
        self.constants = load_constants(self.constants_path)
        self.stream = open_camera(self.config)
        logger.debug(
            "EfficientAD 已就绪: model=%s threshold=%.3f 流水线=%s",
            self.model_path.name,
            self.threshold,
            "开" if self.pipeline_enabled else "关",
        )

    # ---- 流水线控制：检测任务在出发 / 到达 / 暂停时调用 ----
    def start_stream(self):
        """开始流水处理（重复调用无副作用）；串行模式下不做任何事。"""
        if self._pipeline is None and self.pipeline_enabled:
            self._pipeline = _Pipeline(self)
            logger.debug("检测流水线已启动")

    def stop_stream(self):
        """暂停流水处理并丢弃在途帧；串行模式下不做任何事。"""
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None
            logger.debug("检测流水线已停止")

    def detect(self):
        if self.bpu is None or self.bpu.model is None or self.stream is None:
            raise RuntimeError("EfficientADDetector 未打开")
        if self._pipeline is not None:
            return self._pipeline.next_result()
        return self._detect_sync()

    # ---- 串行路径（流水线关闭时的原始实现） ----
    def _detect_sync(self):
        sequence, jpeg, capture = self.stream.next_frame(self.last_sequence, timeout=2, timed=True)
        if jpeg is None or sequence == self.last_sequence:
            raise RuntimeError("相机没有输出新的 JPEG 帧")
        self.last_sequence = sequence

        prep_start = time.perf_counter()
        bgr, nv12, size = self._prepare(jpeg)
        prep_ms = (time.perf_counter() - prep_start) * 1000
        features, infer_ms = self.bpu.infer(nv12)
        return self._conclude(sequence, jpeg, capture, size, bgr, features, prep_ms, infer_ms)

    def _prepare(self, jpeg):
        """JPEG → 640x360 BGR → packed NV12。"""
        bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("JPEG 解码失败")
        size = bgr.shape[1], bgr.shape[0]
        bgr = cv2.resize(
            bgr, (WIDTH, HEIGHT), interpolation=RESIZE_MODES[self.resize_mode]
        )
        return bgr, bgr_to_nv12(bgr, self.nv12_mode), size

    def _conclude(self, sequence, jpeg, capture, size, bgr, features, prep_ms, infer_ms):
        """三特征 → 异常图 / 分数 / 峰值 / 画框，返回完整结论字典。"""
        anomaly_map = apply_mask(make_map(*features, self.constants), self.mask)
        raw_cut = raw_threshold(self.constants, self.threshold)
        raw_max = float(anomaly_map.max())
        score = to_score(raw_max, self.constants)
        y, x = np.unravel_index(np.argmax(anomaly_map), anomaly_map.shape)
        peak = (int(x), int(y))
        bright, diff = is_bright_spot(bgr, peak, self.bright_delta, self.bright_radius)
        rejected = False
        if bright and score > self.threshold:
            rejected = True
            score = min(score, self.threshold)
            logger.debug(
                "[检测] 峰值判为亮斑忽略: peak=%s 灰度差=%.1f delta=%.1f",
                peak, diff, self.bright_delta,
            )
        box = anomaly_box(anomaly_map, raw_cut)
        return {
            "sequence": sequence,
            "score": score,
            "threshold": self.threshold,
            "raw_max": raw_max,
            "anomaly_map": anomaly_map,
            "bgr": bgr,
            "jpeg": jpeg,
            "peak": peak,
            "bright_rejected": rejected,
            "bright_diff": round(diff, 1),
            "box": box,
            "capture_tick": capture[0],
            "captured_at": datetime.fromtimestamp(capture[1], timezone.utc).isoformat(),
            **archive.geometry(size, (WIDTH, HEIGHT), self.mask, box),
            "raw_cut": raw_cut,
            "prep_ms": prep_ms,
            "infer_ms": infer_ms,
            "files": [],
        }

    def save_pending(self, result, pending_dir):
        archive.save_pending(result, pending_dir)

    def close(self):
        self.stop_stream()
        if self.stream is not None:
            self.stream.stop()
            self.stream = None
            self.bpu = None
            logger.debug("相机已释放")


class _Pipeline:
    """三段流水线：prep / bpu / post 各占一个线程。

    prep 线程持续解码相机最新帧并刷新 prep 队列（容量 1，旧帧让位新帧，
    保证 BPU 拿到的总是最新画面）；bpu 线程取帧推理后交给 post 队列
    （容量 2）；post 线程算异常图进结果队列（容量 2）。队列满时生产端
    阻塞等待，吞吐自然 pace 到消费端（detect 的调用节奏）。
    线程内异常记入 self.error，由 next_result 抛给上层任务失败路径。
    """

    def __init__(self, detector, frame_source=None):
        """frame_source：可替换的帧源迭代器，yield (sequence, jpeg)；
        None 表示用相机流。bench 工具用它注入图片目录。"""
        self.detector = detector
        self.frame_source = frame_source
        self.prep_q = queue.Queue(maxsize=1)
        self.post_in = queue.Queue(maxsize=2)
        self.result_q = queue.Queue(maxsize=2)
        self.error = None
        self.running = True
        self.threads = [
            threading.Thread(target=self._prep_loop, daemon=True, name="ad-prep"),
            threading.Thread(target=self._bpu_loop, daemon=True, name="ad-bpu"),
            threading.Thread(target=self._post_loop, daemon=True, name="ad-post"),
        ]
        for thread in self.threads:
            thread.start()

    # ---- 对外 ----
    def next_result(self):
        if self.error is not None:
            raise self.error
        try:
            return self.result_q.get(timeout=5.0)
        except queue.Empty:
            if self.error is not None:
                raise self.error
            raise RuntimeError("流水线 5 秒没有产出结论（相机停流或线程异常退出）")

    def stop(self):
        self.running = False
        for thread in self.threads:
            thread.join(timeout=3.0)
        if any(thread.is_alive() for thread in self.threads):
            logger.warning("[检测] 流水线线程未在 3 秒内退出，等待进程退出时回收")

    # ---- 内部 ----
    def _fail(self, exc):
        if self.error is None:
            self.error = exc
        self.running = False

    @staticmethod
    def _put_newest(q, item):
        """容量 1 的刷新式写入：队列满时丢弃旧项，始终保留最新帧。"""
        try:
            q.put_nowait(item)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            q.put_nowait(item)

    def _put_paced(self, q, item):
        """带停止检查的阻塞写入；停止后在途项直接丢弃。"""
        while self.running:
            try:
                q.put(item, timeout=0.2)
                return
            except queue.Full:
                continue

    def _prep_loop(self):
        detector = self.detector
        try:
            while self.running:
                if self.frame_source is not None:
                    sequence, jpeg = next(self.frame_source)
                    capture = (time.monotonic(), time.time())
                else:
                    sequence, jpeg, capture = detector.stream.next_frame(
                        detector.last_sequence, timeout=0.5, timed=True
                    )
                    if jpeg is None or sequence == detector.last_sequence:
                        if not detector.stream.running:
                            raise RuntimeError("相机停流，无法获取新帧")
                        continue
                    detector.last_sequence = sequence
                start = time.perf_counter()
                bgr, nv12, size = detector._prepare(jpeg)
                prep_ms = (time.perf_counter() - start) * 1000
                self._put_newest(self.prep_q, (sequence, jpeg, capture, size, bgr, nv12, prep_ms))
        except Exception as exc:
            logger.exception("[检测] 流水线 prep 线程异常")
            self._fail(exc)

    def _bpu_loop(self):
        detector = self.detector
        try:
            while self.running:
                try:
                    sequence, jpeg, capture, size, bgr, nv12, prep_ms = self.prep_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                features, infer_ms = detector.bpu.infer(nv12)
                self._put_paced(
                    self.post_in, (sequence, jpeg, capture, size, bgr, features, prep_ms, infer_ms)
                )
        except Exception as exc:
            logger.exception("[检测] 流水线 bpu 线程异常")
            self._fail(exc)

    def _post_loop(self):
        detector = self.detector
        try:
            while self.running:
                try:
                    item = self.post_in.get(timeout=0.2)
                except queue.Empty:
                    continue
                sequence, jpeg, capture, size, bgr, features, prep_ms, infer_ms = item
                result = detector._conclude(
                    sequence, jpeg, capture, size, bgr, features, prep_ms, infer_ms
                )
                self._put_paced(self.result_q, result)
        except Exception as exc:
            logger.exception("[检测] 流水线 post 线程异常")
            self._fail(exc)
