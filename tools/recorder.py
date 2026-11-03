"""ffmpeg 直采录制：UVC 出来的本来就是 MJPG，这里只搬字节，不重新编码。

为什么不用 cv2.VideoWriter：板端实测写一帧 1080p MJPG 要 284ms（2.6fps），
同一帧 cv2.imencode 只要 45ms，慢在写入那条路径上。ffmpeg 拿 -c:v copy
把相机吐的 JPEG 流原样封进容器，CPU 几乎为零，时长按驱动时间戳走。
"""

import shutil
import signal
import subprocess
import tempfile
import time

SETTLE = 0.4  # 起步后观察这么久，能抓到"设备被占"这类立刻退出
STOP_TIMEOUT = 6.0  # SIGINT 之后等 ffmpeg 写完索引
SIGINT_EXIT = 255  # ffmpeg 被信号终止时的返回码，正常收尾也算这个


def _input_args(dev, size, fps):
    # -framerate 只是向 V4L2 请求的帧间隔，实际出多少帧由相机决定；
    # 容器里的时长按驱动时间戳走，这个值不承担"标称帧率"的角色。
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

    @property
    def running(self):
        return self.proc is not None

    def start(self, dev, path, size, fps):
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
                proc.kill()
                proc.wait()

        msg = "" if proc.returncode in (0, SIGINT_EXIT) else _tail(self._err)
        if self._err:
            self._err.close()
        self._err = None

        if msg:
            return False, f"ffmpeg 中途出错（返回码 {proc.returncode}）: {msg}"
        return True, dur
