import logging
import threading
import time
from pathlib import Path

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

PROJECT_DIR = Path(__file__).resolve().parents[1]
LEARN_REQUEST_FLAG = PROJECT_DIR / "learn_request.flag"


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


# 一个线程同时检查开始和停止继电器，并把触发结果交给主程序。
def monitor_position(event_queue, start_pin, stop_pin, start_event, stop_event):
    previous_start = GPIO.input(start_pin)
    previous_stop = GPIO.input(stop_pin)
    last_position = None

    while True:
        current_start = GPIO.input(start_pin)
        current_stop = GPIO.input(stop_pin)

        start_triggered = previous_start == GPIO.HIGH and current_start == GPIO.LOW
        stop_triggered = previous_stop == GPIO.HIGH and current_stop == GPIO.LOW

        if start_triggered and last_position != start_pin:
            last_position = start_pin
            logger.info("开始继电器触发: pin=%s", start_pin)
            event_queue.put(start_event)

        if stop_triggered and last_position != stop_pin:
            last_position = stop_pin
            logger.info("停止继电器触发: pin=%s", stop_pin)
            event_queue.put(stop_event)

        previous_start = current_start
        previous_stop = current_stop
        time.sleep(0.02)


def start_position_monitor(
    event_queue,
    start_pin=START_PIN,
    stop_pin=STOP_PIN,
    start_event="开始限位",
    stop_event="停止限位",
    setup_pins=True,
):
    if start_pin == stop_pin:
        raise ValueError("开始和停止继电器不能使用同一个引脚")

    if setup_pins:
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BOARD)
        GPIO.setup(start_pin, GPIO.IN)
        GPIO.setup(stop_pin, GPIO.IN)

    threading.Thread(
        target=monitor_position,
        args=(event_queue, start_pin, stop_pin, start_event, stop_event),
        daemon=True,
    ).start()

    logger.info("继电器监听已启动: start_pin=%s, stop_pin=%s", start_pin, stop_pin)


def monitor_learn_button(event_queue):
    while True:
        if wait_for_trigger(SWITCH_PIN):
            logger.info("学习按钮触发: pin=%s", SWITCH_PIN)
            event_queue.put("学习请求")


def monitor_learn_request_file(event_queue):
    while True:
        if LEARN_REQUEST_FLAG.exists():
            LEARN_REQUEST_FLAG.unlink()
            logger.info("检测到文件学习请求")
            event_queue.put("学习请求")
        time.sleep(0.5)


def start_monitors(event_queue):
    """生产入口用：初始化 GPIO 并启动全部监听线程。

    设备自检/继电器测试不在这里，见 hardware/test_hardware.py——
    测试通过后才启动 main，main 只负责监听和事件分发。
    """
    setup_gpio()
    logger.info("GPIO 初始化完成")

    start_position_monitor(event_queue, setup_pins=False)

    threading.Thread(
        target=monitor_learn_button,
        args=(event_queue,),
        daemon=True,
    ).start()

    threading.Thread(
        target=monitor_learn_request_file,
        args=(event_queue,),
        daemon=True,
    ).start()


def cleanup_gpio():
    GPIO.cleanup()
