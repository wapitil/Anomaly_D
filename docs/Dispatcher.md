Dispatcher 的整体工作流程如下：

```python
def step(self):
        now = time.monotonic()
        self._drain_events() # GPIO 事件
        self._read_notes()   # 采集完成、启动失败、任务崩溃
        self._read_result()  # 读取 检测结果
        self._read_error()   # 读取 线程异常
        if now - self.last_beat >= self.beat:
            self._beat(now)  # 日志打印
```

刚开始时

- self.phase="running" 说明推理程序在运行中
    - running 状态下收到“学习”请求，进入学习流程
        - 学习中遇到“停机”，立马停机，但是这里最好有一个处理，在网页上？
- 机器检测出异常，发送"alert"，此时网页端来进行判断
- 误报按 “复机”，回running;&#32;
- 确实有问题 按 “停机” 亮红灯，回stop;
    - 在停机状态下收到除了“复机”以外的信号，全部忽略
- 网页端确认瑕疵处理完毕，回 running

&nbsp;

出现错误：

- 相机打不开/ BPU加载不出来。推理线程保持空闲，重新尝试相机/BPU?
- 无法启动任务？为什么会出现这样的问题？我觉得很多处理可能有些没必要，或者说空闲这个词语不正确，需要重新修改吧。

&nbsp;

### 指示灯说明

| 指示灯状态 | 含义说明 |
| --- | --- |
| 绿灯常亮 | 设备检测中 |
| 绿灯闪烁 | 设备学习中 |
| 红灯常亮 | 设备停机 |
| 红灯闪烁 | 发现瑕疵 |
