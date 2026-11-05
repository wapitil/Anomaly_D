"""限位/光电传感器现场测试——不需要懂边沿，看最后的结论就行。

跑法:
    python trigger_test.py

现场操作:
    1. 启动后先别动车，看一眼"初始状态"
    2. 让小车正常跑一趟巡检（从起点出发 → 到终点 → 返回起点）
    3. 按 Ctrl+C，看最后的统计结论

输出含义:
    "被遮住"        = 车挡住了这个传感器
    "松开（遮了 X 秒）" = 车离开，且这次遮挡持续了 X 秒
    最后会直接判断：每次遮挡是"车经过"还是"车停在那儿"
"""

import time

import Hobot.GPIO as GPIO

PINS = {3: "起点", 5: "终点"}

state = {}  # pin -> {"遮住开始时间", "每次时长列表", "次数"}


def now_text():
    return time.strftime("%H:%M:%S")


def on_change(pin):
    level = GPIO.input(pin)
    s = state[pin]
    if level == 0:
        s["low_since"] = time.monotonic()
        print(f"{now_text()}  {pin}号({PINS[pin]}) 被遮住", flush=True)
        return

    if s["low_since"] is None:
        print(
            f"{now_text()}  {pin}号({PINS[pin]}) 松开（启动时就是遮住的）", flush=True
        )
        return

    lasted = time.monotonic() - s["low_since"]
    s["low_since"] = None
    s["durations"].append(lasted)
    print(
        f"{now_text()}  {pin}号({PINS[pin]}) 松开，这次遮了 {lasted:.2f} 秒",
        flush=True,
    )


def report():
    print("\n======== 结果 ========")
    for pin, name in PINS.items():
        s = state[pin]
        n = len(s["durations"])
        if n == 0:
            print(f"{pin}号({name}): 整个过程没被遮住过")
            continue

        times = "、".join(f"{d:.2f}s" for d in s["durations"])
        avg = sum(s["durations"]) / n
        if avg > 3:
            judge = "车是停在这里的（保持型信号），不是经过"
        elif avg < 1:
            judge = "车是经过的（一闪而过）"
        else:
            judge = "介于两者之间，需要现场确认"
        print(f"{pin}号({name}): 被遮 {n} 次，每次 {times}")
        print(f"    平均 {avg:.2f} 秒 → {judge}")
    print("=====================")


def main():
    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BOARD)
    for pin in PINS:
        GPIO.setup(pin, GPIO.IN)
        state[pin] = {"low_since": None, "durations": []}

    print("初始状态（1=没遮挡，0=被遮住）:")
    for pin, name in PINS.items():
        print(f"    {pin}号({name}) = {GPIO.input(pin)}")

    for pin in PINS:
        GPIO.add_event_detect(pin, GPIO.BOTH, callback=on_change)

    print("\n开始监听。现在让小车正常跑一趟巡检，跑完按 Ctrl+C。\n", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        GPIO.cleanup()
        report()


if __name__ == "__main__":
    main()
