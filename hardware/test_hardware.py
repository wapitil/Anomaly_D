import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from hardware import device

__test__ = False


# 同时等待两个外部继电器，哪个先触发就打印哪个。
def test_relay_input():
    print("\n请触发开始继电器或停止继电器，按 Ctrl+C 可以退出。")

    previous_start = device.GPIO.input(device.START_PIN)
    previous_stop = device.GPIO.input(device.STOP_PIN)

    try:
        while True:
            current_start = device.GPIO.input(device.START_PIN)
            current_stop = device.GPIO.input(device.STOP_PIN)

            if previous_start == device.GPIO.HIGH and current_start == device.GPIO.LOW:
                print(f"开始继电器被触发，BOARD 引脚 {device.START_PIN}")
                return

            if previous_stop == device.GPIO.HIGH and current_stop == device.GPIO.LOW:
                print(f"停止继电器被触发，BOARD 引脚 {device.STOP_PIN}")
                return

            previous_start = current_start
            previous_stop = current_stop
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("\n已停止继电器测试")


def test_learn_button():
    print(f"\n请按学习按钮，BOARD 引脚 {device.SWITCH_PIN}，按 Ctrl+C 可以退出。")

    try:
        while True:
            if device.wait_for_trigger(device.SWITCH_PIN):
                print("学习按钮被触发")
                return
    except KeyboardInterrupt:
        print("\n已停止学习按钮测试")


def test_alarm_relay():
    answer = input("停机继电器将动作 2 秒，输入 y 确认: ").strip().lower()
    if answer != "y":
        print("已取消")
        return

    print(f"停机继电器已触发，BOARD 引脚 {device.ALARM_PIN}")
    device.alarm_on()
    time.sleep(2)
    device.alarm_off()
    print("停机继电器已关闭")


def test_rgb_light():
    print("红灯亮")
    device.rgb_red()
    time.sleep(1)

    print("绿灯亮")
    device.rgb_green()
    time.sleep(1)

    print("蓝灯亮")
    device.rgb_blue()
    time.sleep(1)

    device.rgb_off()
    print("三色灯已关闭")


def print_menu():
    print("""
硬件测试
1. 测试开始/停止继电器
2. 测试学习按钮
3. 测试停机继电器输出
4. 测试三色灯
0. 退出
""")


def main():
    device.setup_gpio()

    while True:
        print_menu()
        choice = input("请选择: ").strip()

        if choice == "1":
            test_relay_input()
        elif choice == "2":
            test_learn_button()
        elif choice == "3":
            test_alarm_relay()
        elif choice == "4":
            test_rgb_light()
        elif choice == "0":
            return
        else:
            print("请输入 0、1、2、3 或 4")


if __name__ == "__main__":
    try:
        main()
    finally:
        device.alarm_off()
        device.rgb_off()
        device.cleanup_gpio()
