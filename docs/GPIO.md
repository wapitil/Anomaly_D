# 硬件 GPIO

所有引脚使用 `GPIO.BOARD` 物理编号，具体数值集中在 `config/pipeline.json`
的 `gpio` 字段，代码里不写死。旧 `pipeline/device.py` 已删除
（备份在 `backup/device.py.bak-20261127`），生产硬件接口由
`deploy/device_gpio.py` 承担。

## 文件职责

| 文件 | 用途 |
| --- | --- |
| `deploy/device_gpio.py` | 生产 GPIO 原语（四个信号）+ `SelfCheck` 硬件自检状态机 |
| `main.py` | 调用 `gpio.setup` / `start_position_monitor` / `monitor_learn_button` 完成装配 |

`main.py` 启动时注册监听，硬件回调只把事件（出发 / 到达 / 学习请求）
放入主事件队列；检测、采集、停机等阶段切换全部由 `deploy/run_dispatch.py`
处理，GPIO 层不知道业务状态。

## 信号一览

| 设备 | 默认引脚 | 方向 | 触发条件 | 生产代码 |
| --- | ---: | --- | --- | --- |
| 出发位传感器 | 3 | 输入 | 车离开（低 → 高）才有效 | 位置监听 |
| 停车位传感器 | 5 | 输入 | 车到达（高 → 低）才有效 | 位置监听 |
| 学习按钮 | 7 | 输入 | 按下（下降沿） | 学习监听线程 |
| 报警/停机 | 15 | 输出 | 高电平报警 | 停机时拉高，复机拉低 |
| 三色灯 R/G/B | 11/13/19 | 输出 | 低电平点亮 | **只在 SelfCheck 里用** |

## 事件判向与去重

两个位置传感器都是光电式：被车挡住读低电平。车平时停在出发位上，
3 号一直被遮住，车离开那一下变回高电平；5 号平时空着，车头掠过时变低。
两者都按 `GPIO.BOTH` 注册回调，方向在回调里读电平判断：

- `start_position_monitor`（`gpio.add_event_detect`，bouncetime 200/500ms）
  - 出发位：只有读到高电平才发 `出发` 事件（低电平是车挡住，忽略）
  - 停车位：只有读到低电平才发 `到达` 事件（高电平是车返程掠过，忽略）
  - 同一引脚连续两次触发只认第一次（`last_position` 去重）
- `monitor_learn_button`（常驻线程 `wait_for_edge` FALLING，bouncetime 200ms）
  - 每次按下发一个 `学习请求`，仅运行阶段有效（dispatch 决定）

## SelfCheck 自检

一次性状态机：先驱动输出项等人确认，再等输入项电平变化。
三色灯只在这里点亮（验证三路输出），生产检测/采集流程不碰 RGB。
RGB 引脚在 `gpio` 配置里不填的话自检自动跳过 rgb 项。

```python
from pipeline.gpio import SelfCheck

check = SelfCheck(config["gpio"])
check.start()
check.snapshot()                 # 网页/工具轮询进度
check.confirm("alarm", True)     # 输出项人工确认，超时 30s 判失败
```

自检步骤：报警器响一声（人工确认）→ 三色灯依次亮红绿蓝（人工确认）→
遮挡出发位光电 → 遮挡/掠过停车位光电 → 拨动学习开关（输入项 30s 超时）。
自检结束时 `GPIO.cleanup()`，与生产流程互不影响（分时使用）。

## 现场诊断顺序

1. 停止主程序和其它占用 GPIO 的程序。
2. 跑 `SelfCheck`（从调试入口或 Python REPL），确认报警器、三色灯
   可驱动，三个输入都能等到电平变化。
3. 起主程序 `python3 main.py`，看启动日志 `GPIO 就绪：学习=7 出发=3 停车=5 报警=15`
   和 `位置监听已就绪`，然后推车走一趟，确认日志里出现
   `车离开出发位` / `车到停车位`。
4. 出发位重复触发会打 `出发位重复触发（PIN 3），忽略`——说明去重在工作，
   不是故障。
