"""GPIO 原语与生产状态灯：出发位 / 学习按钮 / 报警器 / 三色灯。

出发位上升沿记录出发时刻，下降沿表示回到原位。

三色灯低电平点亮，红绿同亮混为黄色；生产中由 dispatcher 按显示状态
驱动（检测中绿常亮、采集中绿闪、异常红闪、停机红常亮、未检测不亮）。
"""

import logging
import time

logger = logging.getLogger(__name__)

GPIO = None

# 闪烁节奏：tick_lights 每 0.1s 调一次，每 5 次翻转电平，周期约 1s。
BLINK_TICKS = 5

GPIO_OBJ = None


def _gpio():
    global GPIO
    if GPIO is None:
        import Hobot.GPIO as module

        GPIO = module
    return GPIO


# ---------------- 初始化 ----------------

_light_pins = None  # {"red": pin, "green": pin, "blue": pin} 或 None


def setup(pins):
    gpio = _gpio()
    gpio.setwarnings(False)
    gpio.setmode(gpio.BOARD)

    alarm = int(pins['alarm_pin'])
    if any(int(value) == alarm for key, value in pins.items() if key.endswith('_pin') and key != 'alarm_pin'):
        raise ValueError('报警脚与其他引脚冲突')
    gpio.setup(alarm, gpio.OUT, initial=gpio.HIGH)
    gpio.setup(int(pins["learn_pin"]), gpio.IN)
    gpio.setup(int(pins["start_pin"]), gpio.IN)

    global _light_pins
    if all(key in pins for key in ("rgb_red_pin", "rgb_green_pin", "rgb_blue_pin")):
        _light_pins = {
            "red": int(pins["rgb_red_pin"]),
            "green": int(pins["rgb_green_pin"]),
            "blue": int(pins["rgb_blue_pin"]),
        }
        # 低电平点亮，先全灭
        for pin in _light_pins.values():
            gpio.setup(pin, gpio.OUT, initial=gpio.HIGH)

    logger.debug(
        "GPIO 就绪：学习=%s 出发=%s 报警=%s 灯=%s",
        pins["learn_pin"],
        pins["start_pin"],
        pins["alarm_pin"],
        "有" if _light_pins else "无",
    )


# ---------------- 报警器 ----------------


def alarm_on(pin):
    _gpio().output(int(pin), _gpio().HIGH)


def alarm_off(pin):
    _gpio().output(int(pin), _gpio().LOW)


# ---------------- 生产状态灯 ----------------
# dispatcher 在显示状态变化时调 set_color + set_blink，每个 tick 调
# tick_lights 驱动闪烁翻转。内部状态仅由这两个入口修改。

_light_color = None
_light_blink = False
_light_on = True
_blink_counter = 0


def _apply(color):
    """把颜色写到引脚。yellow = 红绿同亮。"""
    if _light_pins is None:
        return
    names = {"yellow": ("red", "green")}.get(color, (color,) if color else ())
    for name, pin in _light_pins.items():
        _gpio().output(pin, _gpio().LOW if name in names else _gpio().HIGH)


def set_color(color):
    """设置灯颜色：red / green / yellow / None(灭)。同时关闭闪烁。"""
    global _light_color, _light_blink, _blink_counter, _light_on
    _light_color = color
    _light_blink = False
    _blink_counter = 0
    _light_on = True
    _apply(color)


def set_blink(on):
    """开关闪烁。开启后由 tick_lights 翻转；关闭立即恢复常亮。"""
    global _light_blink, _blink_counter, _light_on
    _light_blink = bool(on)
    _blink_counter = 0
    _light_on = True
    if not on:
        _apply(_light_color)


def tick_lights():
    """闪烁驱动，dispatcher 每个 tick（0.1s）调用一次。"""
    global _blink_counter, _light_on
    if not _light_blink or _light_color is None:
        return
    _blink_counter += 1
    if _blink_counter >= BLINK_TICKS:
        _blink_counter = 0
        _light_on = not _light_on
        _apply(_light_color if _light_on else None)


# ---------------- 位置监听 ----------------


def start_position_monitor(event_queue, pins):
    """低电平到位，高电平出发。启动时若在途中，等待下一次出发。"""
    gpio = _gpio()
    pin = int(pins["start_pin"])
    last = gpio.input(pin)

    def on_edge(channel):
        nonlocal last
        level = gpio.input(channel)
        if level == last:
            return
        last = level
        if level:
            event_queue.put(("出发", time.monotonic()))
        else:
            event_queue.put("到达")
        logger.debug("出发位 PIN %s 电平=%s", channel, level)

    gpio.add_event_detect(pin, gpio.BOTH, callback=on_edge, bouncetime=200)


def monitor_learn_button(event_queue, pin):
    """学习按钮：下降沿触发一次采集请求。"""
    gpio = _gpio()
    pin = int(pin)
    while True:
        triggered = gpio.wait_for_edge(pin, gpio.FALLING, bouncetime=200, timeout=1000)
        if triggered == pin:
            logger.debug("学习按钮触发: pin=%s", pin)
            event_queue.put("学习请求")


def cleanup():
    if GPIO is not None:
        GPIO.cleanup()
