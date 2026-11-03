"""ffmpeg 直采录制：UVC 出来的本来就是 MJPG，这里只搬字节，不重新编码。

为什么不用 cv2.VideoWriter：板端实测写一帧 1080p MJPG 要 284ms（2.6fps），
同一帧 cv2.imencode 只要 45ms，慢在写入那条路径上。ffmpeg 拿 -c:v copy
把相机吐的 JPEG 流原样封进容器，CPU 几乎为零，时长按驱动时间戳走。

注意：ffmpeg 起流之后**不要**再对这个设备跑 v4l2-ctl 改控制项。UVC 驱动
会因此重置视频流，ffmpeg 已排队的 buffer 全部失效，报
`ioctl(VIDIOC_QBUF): Bad file descriptor`，录制直接废掉。
参数一律在 start() 之前写好。
"""

import shutil
import signal
import subprocess
import tempfile
import threading
import time

SETTLE = 0.4  # 起步后观察这么久，能抓到"设备被占"这类立刻退出
STOP_TIMEOUT = 4.0  # SIGINT 之后等 ffmpeg 写完索引
TERM_TIMEOUT = 2.0  # SIGINT 不理人时退一步用 SIGTERM
CLEAN_CODES = (0, 255, -signal.SIGTERM)  # 0=正常，255=SIGINT，-15=SIGTERM


def _input_args(dev, size, fps):
    # -framerate 要和相机声明过的档位一致：给一个它没声明的值，驱动只能
    # 自己凑，时间戳和文件时长都会跟着歪。实际出多少帧仍由相机决定。
    return [
        "-f",
        "v4l2",
        "-input_format",
        "mjpeg",
        "-video_size",
        f"{size[0]}x{size[1]}",
        "-framerate",
        f"{fps:g}",
        "-i",
        dev,
    ]


def _tail(handle, limit=300):
    """取 stderr 临时文件的最后一段，用来解释 ffmpeg 为什么退出。"""
    if handle is None:
        return ""
    try:
        handle.seek(0)
        return handle.read()[-limit:].strip()
    except (OSError, ValueError):
        return ""


class Recorder:
    """一次录一个文件。start/stop 不重入，path 保留最近一次的输出。"""

    def __init__(self):
        self.proc = None
        self.path = None
        self.t0 = None
        self._err = None
        self._lock = threading.Lock()  # 两个页面操作同时点停止时只收尾一次

    @property
    def running(self):
        return self.proc is not None

    def start(self, dev, path, size, fps):
        with self._lock:
            if self.proc is not None:
                return False, "已在录制中"
            if not shutil.which("ffmpeg"):
                return False, "没有 ffmpeg，直采录制不可用"

            # stderr 落临时文件而不是管道：管道写满会把 ffmpeg 卡死，
            # 而我们只在它退出时才去读这段文本。
            err = tempfile.TemporaryFile(mode="w+")
            cmd = ["ffmpeg", "-y", "-loglevel", "error"] + _input_args(dev, size, fps)
            cmd += ["-c:v", "copy", path]

            t0 = time.time()
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=err,
                )
            except OSError as e:
                err.close()
                return False, f"ffmpeg 起不来: {e}"

            time.sleep(SETTLE)
            if proc.poll() is not None:  # 设备被占、参数不被接受，都会立刻退
                msg = _tail(err)
                err.close()
                return False, msg or f"ffmpeg 立刻退出（返回码 {proc.returncode}）"

            self.proc, self.path, self.t0, self._err = proc, path, t0, err
            return True, path

    def stop(self):
        """停流并等文件收尾。返回 (是否正常, 用时秒数) 或 (False, 错误说明)。"""
        with self._lock:
            if self.proc is None:
                return False, "当前没有录制任务"

            proc = self.proc
            dur = round(time.time() - self.t0, 1)
            self.proc = self.t0 = None

            if proc.poll() is None:
                # 等同 Ctrl-C：ffmpeg 收到 SIGINT 会写完 AVI 索引再退出，
                # 直接 kill 会留下打不开的文件。
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=STOP_TIMEOUT)
                except subprocess.TimeoutExpired:
                    proc.terminate()  # SIGTERM 还会走一遍收尾
                    try:
                        proc.wait(timeout=TERM_TIMEOUT)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()

            code = proc.returncode
            msg = "" if code in CLEAN_CODES else _tail(self._err)
            if self._err:
                self._err.close()
            self._err = None

            if msg:
                return False, f"ffmpeg 中途出错（返回码 {code}）: {msg}"
            return True, dur
