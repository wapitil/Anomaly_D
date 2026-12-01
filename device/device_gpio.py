"""GPIO 原语与硬件自检：出发位 / 停车位 / 学习按钮 / 报警灯。

从旧 device.py 精简而来：生产只保留四个信号；三色灯仅用于 SelfCheck
自检输出（低电平点亮），生产代码不碰 RGB。引脚编号由配置传入，
Hobot.GPIO 延迟导入，方便在 PC 上做语法检查和单元测试。
边沿方向与去重逻辑沿用板端验证过的方案：两个传感器都注册双边沿，
回调里按电平判方向，同一引脚连续触发只认第一次。
"""

import logging
import threading
import time

logger = logging.getLogger(__name__)

GPIO = None


def _gpio():
    global GPIO
    if GPIO is None:
        import Hobot.GPIO as module

        GPIO = module
    return GPIO


def setup(pins):
    gpio = _gpio()
    gpio.setwarnings(False)
    gpio.setmode(gpio.BOARD)

    gpio.setup(int(pins["learn_pin"]), gpio.IN)
    gpio.setup(int(pins["start_pin"]), gpio.IN)
    gpio.setup(int(pins["stop_pin"]), gpio.IN)
    gpio.setup(int(pins["alarm_pin"]), gpio.OUT, initial=gpio.LOW)
    logger.info(
        "GPIO 就绪：学习=%s 出发=%s 停车=%s 报警=%s",
        pins["learn_pin"],
        pins["start_pin"],
        pins["stop_pin"],
        pins["alarm_pin"],
    )


def alarm_on(pin):
    _gpio().output(int(pin), _gpio().HIGH)


def alarm_off(pin):
    _gpio().output(int(pin), _gpio().LOW)


def start_position_monitor(event_queue, pins):
    """注册出发/到达监听；事件写入队列，无常驻轮询线程。"""
    gpio = _gpio()
    start_pin, stop_pin = int(pins["start_pin"]), int(pins["stop_pin"])
    if start_pin == stop_pin:
        raise ValueError("出发位和停车位不能使用同一个引脚")

    last_position = None
    lock = threading.Lock()
    labels = {
        start_pin: (
            "出发",
            "车离开出发位（PIN %s）",
            "出发位重复触发（PIN %s），忽略",
        ),
        stop_pin: (
            "到达",
            "车到停车位（PIN %s）",
            "车开始返程，不参与检测（PIN %s），忽略",
        ),
    }

    def on_edge(pin):
        nonlocal last_position
        event, message, skip = labels[pin]
        level = gpio.input(pin)
        if pin == start_pin:
            if not level:
                return
        elif level:
            return
        with lock:
            if pin == last_position:
                logger.info(skip, pin)
                return
            last_position = pin
        logger.info(message, pin)
        event_queue.put(event)

    gpio.add_event_detect(start_pin, gpio.BOTH, callback=on_edge, bouncetime=200)
    gpio.add_event_detect(stop_pin, gpio.BOTH, callback=on_edge, bouncetime=500)
    logger.info("位置监听已就绪：出发 PIN %s，停车 PIN %s", start_pin, stop_pin)


def monitor_learn_button(event_queue, pin):
    """学习按钮：下降沿触发一次采集请求。"""
    gpio = _gpio()
    pin = int(pin)
    while True:
        triggered = gpio.wait_for_edge(
            pin, gpio.FALLING, bouncetime=200, timeout=1000
        )
        if triggered == pin:
            logger.info("学习按钮触发: pin=%s", pin)
            event_queue.put("学习请求")


def cleanup():
    if GPIO is not None:
        GPIO.cleanup()


# ---------------- 硬件自检 ----------------
# 一次性自检状态机：输出项驱动后等人确认，输入项等电平变化。
# 三色灯只在这里用：生产代码不碰 RGB，自检时验证三路输出都能点亮。

PENDING, ACTION, CONFIRM, WAITING, PASS, FAIL = (
    "pending", "action", "confirm", "waiting", "pass", "fail"
)
TERMINAL = (PASS, FAIL)
COLOR_SECONDS = 3.0
GAP_SECONDS = 0.6
ALARM_SECONDS = 0.8
WAIT_SECONDS = 30
CONFIRM_TIMEOUT = 30


class SelfCheck:
    """一次 GPIO 硬件自检。

    start() 起后台线程；网页/工具轮询 snapshot() 展示进度，
    输出项用 confirm(step_id, ok) 人工确认。引脚来自 config/pipeline.json。
    """

    def __init__(self, pins):
        self.pins = {key: int(value) for key, value in pins.items()}
        self.rgb_pins = None
        if all(key in self.pins for key in ("rgb_red_pin", "rgb_green_pin", "rgb_blue_pin")):
            self.rgb_pins = (
                self.pins["rgb_red_pin"],
                self.pins["rgb_green_pin"],
                self.pins["rgb_blue_pin"],
            )

        steps = [
            ("alarm", "报警器", "out", "报警器应响一声，请确认听到了"),
        ]
        if self.rgb_pins:
            steps.append(
                ("rgb", "三色灯", "out", "三色灯应依次亮红、绿、蓝，请确认都看到了")
            )
        steps += [
            ("start", "出发位光电", "in", "请遮挡出发位光电（或移开车）"),
            ("stop", "停车位光电", "in", "请遮挡停车位光电（或推车经过）"),
            ("switch", "学习开关", "in", "请拨动/按下学习开关"),
        ]
        self.steps = steps
        self.step_ids = [step[0] for step in steps]

        self._lock = threading.Lock()
        self._confirms = {}
        self._running = False
        self._thread = None
        self._states = {}

    # ---------- 对外 ----------
    def start(self):
        with self._lock:
            if self._running:
                return False, "自检正在进行"
            self._states = {sid: {"status": PENDING, "detail": ""} for sid in self.step_ids}
            self._confirms = {}
            self._running = True
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return True, "自检已开始"

    def confirm(self, step_id, ok):
        with self._lock:
            if not self._running:
                return False, "当前没有自检"
            state = self._states.get(step_id)
            if state is None or state["status"] != CONFIRM:
                return False, "这一步不在等待确认"
            self._confirms[step_id] = bool(ok)
        return True, "已记录"

    def snapshot(self):
        with self._lock:
            steps = []
            for sid, name, kind, prompt in self.steps:
                state = self._states.get(sid, {"status": PENDING, "detail": ""})
                steps.append(
                    {
                        "id": sid,
                        "name": name,
                        "kind": kind,
                        "prompt": prompt,
                        "status": state["status"],
                        "detail": state["detail"],
                    }
                )
            done = all(item["status"] in TERMINAL for item in steps)
            passed = sum(1 for item in steps if item["status"] == PASS)
            return {
                "running": self._running,
                "steps": steps,
                "done": done,
                "passed": passed,
                "total": len(steps),
                "ok": done and passed == len(steps),
            }

    # ---------- 内部 ----------
    def _set(self, sid, status, detail=""):
        with self._lock:
            self._states[sid] = {"status": status, "detail": detail}

    def _wait_confirm(self, sid):
        deadline = time.monotonic() + CONFIRM_TIMEOUT
        while True:
            with self._lock:
                if sid in self._confirms:
                    return self._confirms[sid]
            if time.monotonic() >= deadline:
                self._set(sid, FAIL, "等待确认超时")
                return False
            time.sleep(0.1)

    def _set_color(self, gpio, pin):
        for p in self.rgb_pins:
            gpio.output(p, gpio.LOW if p == pin else gpio.HIGH)

    def _drive(self, gpio, sid):
        if sid == "alarm":
            gpio.output(self.pins["alarm_pin"], gpio.HIGH)
            time.sleep(ALARM_SECONDS)
            gpio.output(self.pins["alarm_pin"], gpio.LOW)
        elif sid == "rgb" and self.rgb_pins:
            for pin in self.rgb_pins:
                self._set_color(gpio, pin)
                time.sleep(COLOR_SECONDS)
                self._set_color(gpio, None)
                time.sleep(GAP_SECONDS)

    def _wait_signal(self, gpio, sid):
        edge = {
            "start": gpio.BOTH,
            "stop": gpio.BOTH,
            "switch": gpio.FALLING,
        }[sid]
        pin = {"start": self.pins["start_pin"], "stop": self.pins["stop_pin"], "switch": self.pins["learn_pin"]}[sid]
        deadline = time.monotonic() + WAIT_SECONDS
        last = gpio.input(pin)
        while True:
            now = gpio.input(pin)
            if edge == gpio.BOTH:
                hit = now != last
            else:
                hit = bool(last) and not now
            last = now
            if hit:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def _init_gpio(self, gpio):
        gpio.setwarnings(False)
        gpio.setmode(gpio.BOARD)
        for pin in (self.pins["start_pin"], self.pins["stop_pin"], self.pins["learn_pin"]):
            gpio.setup(pin, gpio.IN)
        gpio.setup(self.pins["alarm_pin"], gpio.OUT, initial=gpio.LOW)
        if self.rgb_pins:
            for pin in self.rgb_pins:
                gpio.setup(pin, gpio.OUT, initial=gpio.HIGH)

    def _run(self):
        try:
            gpio = _gpio()
        except Exception as error:
            logger.exception("Hobot.GPIO 不可用，自检无法进行")
            self._set(self.step_ids[0], FAIL, f"无法加载 GPIO: {error}")
            with self._lock:
                self._running = False
            return

        try:
            self._init_gpio(gpio)
            for sid, name, kind, prompt in self.steps:
                if kind == "out":
                    self._set(sid, ACTION, "正在驱动输出…")
                    self._drive(gpio, sid)
                    self._set(sid, CONFIRM, prompt)
                    ok = self._wait_confirm(sid)
                    if self._states[sid]["status"] != FAIL:
                        self._set(
                            sid,
                            PASS if ok else FAIL,
                            "人工确认正常" if ok else "人工确认异常",
                        )
                else:
                    self._set(sid, WAITING, prompt)
                    ok = self._wait_signal(gpio, sid)
                    self._set(
                        sid,
                        PASS if ok else FAIL,
                        "信号已收到" if ok else f"{WAIT_SECONDS}秒内没等到触发",
                    )
                    if ok and sid == "switch" and self.rgb_pins:
                        self._set_color(gpio, self.rgb_pins[1])
                        time.sleep(2.0)
                        self._set_color(gpio, None)
            snapshot = self.snapshot()
            logger.info("自检结束: %d/%d 通过", snapshot["passed"], snapshot["total"])
        except Exception:
            logger.exception("自检中途出错")
        finally:
            try:
                gpio.cleanup()
            except Exception:
                pass
            with self._lock:
                self._running = False
