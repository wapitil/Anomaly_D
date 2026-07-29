import logging
import threading
import time
from pathlib import Path

import Hobot.GPIO as GPIO

logger = logging.getLogger(__name__)

########## GPIO 设置 ##########

# 使用物理引脚编号 BOARD
LED_PIN = 37
SWITCH_PIN = 7  # 新布开关
LEFT_PIN = 5  # 左限位
RIGHT_PIN = 3  # 右限位

RED_LED_PIN = 15  # 停机开关
LEARN_REQUEST_FLAG = Path("learn_request.flag")

########## GPIO 设置 ##########

########## 线程保护设置 ##########

last_posi = None
trigger_lock = threading.Lock()
blink_lock = threading.Lock()

########## 线程保护设置 ##########


def setup_gpio():
    GPIO.setmode(GPIO.BOARD)

    # LED,输出
    GPIO.setup(LED_PIN, GPIO.OUT, initial=GPIO.LOW)

    # 开关
    GPIO.setup(SWITCH_PIN, GPIO.IN)

    # 限位器（输入）
    GPIO.setup(LEFT_PIN, GPIO.IN)
    GPIO.setup(RIGHT_PIN, GPIO.IN)

    # 初始化继电器引脚为输出，默认关闭
    GPIO.setup(RED_LED_PIN, GPIO.OUT, initial=GPIO.LOW)

    # 三色 LED 灯，低电平有效，默认关闭
    GPIO.setup(11, GPIO.OUT, initial=GPIO.HIGH)
    GPIO.setup(13, GPIO.OUT, initial=GPIO.HIGH)
    GPIO.setup(19, GPIO.OUT, initial=GPIO.HIGH)


def led_on():
    GPIO.output(LED_PIN, GPIO.HIGH)


def led_off():
    GPIO.output(LED_PIN, GPIO.LOW)


def alarm_on():
    "打开故障报警灯"
    GPIO.output(RED_LED_PIN, GPIO.HIGH)


def alarm_off():
    "关闭故障报警灯"
    GPIO.output(RED_LED_PIN, GPIO.LOW)


def rgb_off():
    GPIO.output(11, GPIO.HIGH)
    GPIO.output(13, GPIO.HIGH)
    GPIO.output(19, GPIO.HIGH)


def rgb_red():
    GPIO.output(11, GPIO.LOW)
    GPIO.output(13, GPIO.HIGH)
    GPIO.output(19, GPIO.HIGH)


def rgb_green():
    GPIO.output(11, GPIO.HIGH)
    GPIO.output(13, GPIO.LOW)
    GPIO.output(19, GPIO.HIGH)


def rgb_blue():
    GPIO.output(11, GPIO.HIGH)
    GPIO.output(13, GPIO.HIGH)
    GPIO.output(19, GPIO.LOW)


def rgb_light_test():
    "依次测试三色 LED"
    rgb_red()
    time.sleep(0.5)
    rgb_green()
    time.sleep(0.5)
    rgb_blue()
    time.sleep(0.5)
    rgb_off()


def led_blink(num):
    """LED闪烁次数"""
    with blink_lock:
        for _ in range(num):
            led_off()
            time.sleep(0.2)  # 亮200ms
            led_on()
            time.sleep(0.2)  # 灭200ms


def posi_detect(channel, event_queue):
    "位置检测"
    global last_posi  # 上一次触发的引脚

    while True:
        detected = GPIO.wait_for_edge(
            channel,
            GPIO.FALLING,
            bouncetime=200,  # 过滤短时间重复抖动
            timeout=1000,  # 定期醒来检查退出状态
        )

        if detected != channel:
            continue

        with trigger_lock:
            # 如果同一侧重复触发，说明还在同一个限位附近抖动，忽略。
            if channel == last_posi:
                logger.info("重复触发，忽略: pin=%s", channel)
                continue

            # 如果不是重复位置，说明运动到对侧，更新位置。
            last_posi = channel

        # logger.info("有效触发: pin=%d", channel)
        # threading.Thread(target=led_blink, args=(2,), daemon=True).start()
        if channel == LEFT_PIN:
            logger.info("到达左侧位置，允许拍照")
            event_queue.put("左限位")

        elif channel == RIGHT_PIN:
            logger.info("到达右侧位置，停止拍照")
            event_queue.put("右限位")


def learn_new_fabric(channel, event_queue):
    "按下按钮，学习新布正样本"

    while True:
        detected = GPIO.wait_for_edge(
            channel,
            GPIO.FALLING,
            bouncetime=200,
            timeout=1000,
        )

        if detected != channel:
            continue

        logger.info("检测到新布学习按钮")
        led_blink(3)
        event_queue.put("学习请求")


def learn_request_file_detect(event_queue):
    "测试用：检测文件信号，模拟学习按钮"
    while True:
        if LEARN_REQUEST_FLAG.exists():
            LEARN_REQUEST_FLAG.unlink()
            logger.info("检测到文件学习请求")
            event_queue.put("学习请求")

        time.sleep(0.5)


def run_gpio_test():
    "命令行测试停机/复机和三色灯"
    while True:
        cmd = input(
            "输入1=停机, 2=复机, r=红灯, g=绿灯, b=蓝灯, o=关灯, t=三色灯测试 "
        ).strip()

        if cmd == "1":
            logger.info("停机")
            alarm_on()

        elif cmd == "2":
            logger.info("复机")
            alarm_off()

        elif cmd == "r":
            logger.info("三色 LED 红灯")
            rgb_red()

        elif cmd == "g":
            logger.info("三色 LED 绿灯")
            rgb_green()

        elif cmd == "b":
            logger.info("三色 LED 蓝灯")
            rgb_blue()

        elif cmd == "o":
            logger.info("三色 LED 关闭")
            rgb_off()

        elif cmd == "t":
            rgb_light_test()

        elif cmd == "q":
            rgb_off()
            break


def check_all_device(event_queue):
    # 初始化GPIO
    setup_gpio()
    logger.info("GPIO 初始化完成")

    # 检测限位器
    threading.Thread(
        target=posi_detect, args=(LEFT_PIN, event_queue), daemon=True
    ).start()
    threading.Thread(
        target=posi_detect, args=(RIGHT_PIN, event_queue), daemon=True
    ).start()

    # 检测学习开关
    threading.Thread(
        target=learn_new_fabric, args=(SWITCH_PIN, event_queue), daemon=True
    ).start()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    setup_gpio()
    run_gpio_test()
    # led_on()
