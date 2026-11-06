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

    #  控制学习的开关
    GPIO.setup(SWITCH_PIN, GPIO.IN)

    # 左右两个光电传感器
    GPIO.setup(START_PIN, GPIO.IN)
    GPIO.setup(STOP_PIN, GPIO.IN)

    # 报警灯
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


# 两个引脚都注册双边沿，方向在回调里按电平自己判：
# 板端实测 GPIOPin 的边沿过滤不可靠，BOTH方法比较可靠
# 交替去重状态由锁保护（回调在 GPIO 库的线程里跑）。
def start_position_monitor(
    event_queue,
    start_pin=START_PIN,
    stop_pin=STOP_PIN,
    start_event="出发",
    stop_event="到达",
):
    """位置监听：边沿中断驱动，无常驻轮询线程。

    调用前先 setup_gpio()；本函数只注册回调，不碰引脚方向。
    两个引脚都报双边沿，方向在这里按电平判：
      - 3 号出发位：车停着时信号一直是被遮住的低电平，变回高电平（车离开）才算出发；
      - 5 号停车位：平时空着是高电平，变成低电平（车头掠过）才算到达。

    车停在停车位外侧，开出停车位回程时还会再掠一次 5 号，同引脚连触忽略。
    """
    if start_pin == stop_pin:
        raise ValueError("开始和停止继电器不能使用同一个引脚")

    last_position = None
    lock = threading.Lock()

    # 每个引脚：要发的事件、正常触发的日志、被判重时的日志
    labels = {
        start_pin: (
            start_event,
            "车离开出发位（PIN %s）",
            "出发位重复触发（PIN %s），忽略",
        ),
        stop_pin: (
            stop_event,
            "车到停车位（PIN %s）",
            "车开始返程，不参与拍照（PIN %s），忽略",
        ),
    }

    def on_edge(pin):
        nonlocal last_position
        event, message, skip = labels[pin]
        level = GPIO.input(pin)
        if pin == start_pin:
            if not level:  # 车还停在出发位上，不算离开
                return
        elif level:  # 车还没到，只是掠过后的松开
            return
        with lock:
            if pin == last_position:
                logger.info(skip, pin)
                return
            last_position = pin
        logger.info(message, pin)
        event_queue.put(event)

    # 双边沿全收，方向在回调里按电平判；bouncetime 只负责压住机械抖动
    GPIO.add_event_detect(start_pin, GPIO.BOTH, callback=on_edge, bouncetime=200)
    GPIO.add_event_detect(stop_pin, GPIO.BOTH, callback=on_edge, bouncetime=500)

    logger.info(
        "位置监听已就绪：PIN %s 出发位（车离开时触发），PIN %s 停车位（车到达时触发）",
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
    # 单独验证位置监听：让车跑一趟巡检，观察事件和去重是否符合预期。
    import queue

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    events = queue.Queue()
    setup_gpio()
    start_position_monitor(events)

    try:
        while True:
            event = events.get()
            print(f"收到事件: {event}")
    except KeyboardInterrupt:
        cleanup_gpio()
