import logging
import threading

import Hobot.GPIO as GPIO

logger = logging.getLogger(__name__)

# 全部使用 BOARD 物理引脚编号。
# LED_PIN = 37  # 这个状态灯已经停用，只保留原来的引脚记录。
SWITCH_PIN = 7
START_PIN = 3
STOP_PIN = 5
ALARM_PIN = 15
RGB_RED_PIN = 11
RGB_GREEN_PIN = 13
RGB_BLUE_PIN = 19


def setup_gpio():
    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BOARD)

    GPIO.setup(SWITCH_PIN, GPIO.IN)
    GPIO.setup(START_PIN, GPIO.IN)
    GPIO.setup(STOP_PIN, GPIO.IN)

    GPIO.setup(ALARM_PIN, GPIO.OUT, initial=GPIO.LOW)

    # 三色灯是低电平点亮，所以默认都设成高电平。
    GPIO.setup(RGB_RED_PIN, GPIO.OUT, initial=GPIO.HIGH)
    GPIO.setup(RGB_GREEN_PIN, GPIO.OUT, initial=GPIO.HIGH)
    GPIO.setup(RGB_BLUE_PIN, GPIO.OUT, initial=GPIO.HIGH)


def alarm_on():
    GPIO.output(ALARM_PIN, GPIO.HIGH)


def alarm_off():
    GPIO.output(ALARM_PIN, GPIO.LOW)


def rgb_off():
    GPIO.output(RGB_RED_PIN, GPIO.HIGH)
    GPIO.output(RGB_GREEN_PIN, GPIO.HIGH)
    GPIO.output(RGB_BLUE_PIN, GPIO.HIGH)


def rgb_red():
    GPIO.output(RGB_RED_PIN, GPIO.LOW)
    GPIO.output(RGB_GREEN_PIN, GPIO.HIGH)
    GPIO.output(RGB_BLUE_PIN, GPIO.HIGH)


def rgb_green():
    GPIO.output(RGB_RED_PIN, GPIO.HIGH)
    GPIO.output(RGB_GREEN_PIN, GPIO.LOW)
    GPIO.output(RGB_BLUE_PIN, GPIO.HIGH)


def rgb_blue():
    GPIO.output(RGB_RED_PIN, GPIO.HIGH)
    GPIO.output(RGB_GREEN_PIN, GPIO.HIGH)
    GPIO.output(RGB_BLUE_PIN, GPIO.LOW)


def wait_for_trigger(pin, timeout=1000):
    triggered_pin = GPIO.wait_for_edge(
        pin,
        GPIO.FALLING,
        bouncetime=200,
        timeout=timeout,
    )
    return triggered_pin == pin


# 两个引脚共用一个边沿回调；交替去重状态由锁保护（回调在 GPIO 库的线程里跑）。
def start_position_monitor(
    event_queue,
    start_pin=START_PIN,
    stop_pin=STOP_PIN,
    start_event="开始限位",
    stop_event="停止限位",
    setup_pins=True,
):
    """边沿中断驱动限位监听，无常驻轮询线程。

    同一引脚连触两次是抖动，忽略；两个引脚交替触发，才算完成一趟巡回。
    """
    if start_pin == stop_pin:
        raise ValueError("开始和停止继电器不能使用同一个引脚")

    if setup_pins:
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BOARD)
        GPIO.setup(start_pin, GPIO.IN)
        GPIO.setup(stop_pin, GPIO.IN)

    last_position = None
    lock = threading.Lock()

    def on_falling(pin):
        nonlocal last_position
        with lock:
            if pin == last_position:
                logger.info("同引脚重触发（回程再过一次），忽略: pin=%s", pin)
                return
            last_position = pin
        event = start_event if pin == start_pin else stop_event
        logger.info("%s继电器触发: pin=%s", "开始" if pin == start_pin else "停止", pin)
        event_queue.put(event)

    GPIO.add_event_detect(start_pin, GPIO.FALLING, callback=on_falling, bouncetime=200)
    GPIO.add_event_detect(stop_pin, GPIO.FALLING, callback=on_falling, bouncetime=200)

    logger.info(
        "继电器边沿监听已启动（add_event_detect）: start_pin=%s, stop_pin=%s",
        start_pin,
        stop_pin,
    )


def monitor_learn_button(event_queue):
    while True:
        if wait_for_trigger(SWITCH_PIN):
            logger.info("学习按钮触发: pin=%s", SWITCH_PIN)
            event_queue.put("学习请求")


def cleanup_gpio():
    GPIO.cleanup()


if __name__ == "__main__":
    # 单独验证限位监听：手动触发继电器，观察去重和交替触发是否符合预期。
    import queue

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    events = queue.Queue()
    start_position_monitor(events)

    try:
        while True:
            event = events.get()
            print(f"收到事件: {event}")
    except KeyboardInterrupt:
        cleanup_gpio()
