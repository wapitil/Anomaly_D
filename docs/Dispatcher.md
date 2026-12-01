Dispatcher 的整体工作流程如下：

```python
def step(self):
    now = time.monotonic()
    self._drain_events()        # GPIO 事件（出发/到达/停机/复机/学习）
    self._read_notes()          # 采集完成、启动失败、任务崩溃
    self._read_result()         # 读取检测结果
    self._read_error()          # 读取线程异常
    self._sync_display_state()  # 显示状态变了 → 打 [状态] 日志 + 点灯
    gpio.tick_lights()          # 驱动灯闪烁（每 0.1s 计数翻转）
    if now - self.last_beat >= self.beat:
        self._beat(now)         # [心跳] 每 5s 打当前显示状态

```

刚开始时

- phase=running 且检测任务在跑 → 显示“检测中”；任务没在跑（开机未启动/启动失败/崩溃）→ 显示“未检测”
    - running 状态下收到“学习”请求，进入学习流程
        - 学习中遇到“停机”，立马停机，但是这里最好有一个处理，在网页上？
- 机器检测出异常，发送"alert"，此时网页端来进行判断
- 误报按 “复机”，回running;&#32;
- 确实有问题 按 “停机” 亮红灯，回stop;
    - 在停机状态下收到除了“复机”以外的信号，全部忽略
- 网页端确认瑕疵处理完毕，回 running

&nbsp;

出现未检测的情况：

&nbsp;

&nbsp;

### 指示灯说明

| 指示灯状态 | 含义说明 |
| --- | --- |
| 绿灯常亮 | 设备检测中 |
| 绿灯闪烁 | 设备学习中 |
| 红灯常亮 | 设备停机 |
| 红灯闪烁 | 发现瑕疵 |
| 不亮 | 未检测 |
