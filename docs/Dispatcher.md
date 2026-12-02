Dispatcher 的整体工作流程如下：

```python
def step(self):
    now = time.monotonic()
    self._drain_events()        # GPIO 事件（出发/到达/停机/复机/学习）
    self._read_notes()          # worker 通知：collect_done / task_error
    self._read_result()         # 读取检测结果（异常则进 alert）
    self._sync_phase()          # running/idle 由 worker.task_name 同步
    self._sync_state()          # phase 变了 → 打 [状态] 日志 + 点灯
    gpio.tick_lights()          # 驱动灯闪烁（每 0.1s 计数翻转）
    if now - self.last_beat >= self.beat:
        self._beat(now)         # [心跳] 每 5s 打当前 phase
```

前四步读“发生了什么”，第五步同步 `running`/`idle`，第六步把 phase 翻译成人看到的灯和日志。函数名前缀就是消息来源：`_handle_event` 处理人的操作，`_read_*` 处理 worker 的汇报，`_sync_*`/`_beat` 是自己说给别人听的。

## 状态：phase 是唯一状态源

五档英文标识，中文含义写在代码注释里：

| phase | 含义 | 谁切换 |
| --- | --- | --- |
| `running` | 检测中：检测任务在跑，逐帧出结论 | worker 任务状态自动同步 |
| `alert` | 发现异常：本趟暂停，等人工裁决 | dispatcher（检出异常） |
| `collecting` | 学习中：采正常图，结束自动回检测 | dispatcher（学习请求） |
| `stop` | 停机：任务已关，报警灯亮，只认复机 | dispatcher（停机命令） |
| `idle` | 未检测：任务没在跑（开机未启动/启动失败/崩溃），不亮灯 | worker 任务状态自动同步 |

关键点：`running` 和 `idle` 不看推理线程是否活着（它从开机就一直在跑），而是看 `worker.task_name`——有检测任务在跑是 `running`，没任务是 `idle`。启动失败和任务崩溃不需要单独处理，任务一关自动变 `idle`。

状态流（正常路径）：

- 开机 → `idle`，检测任务建好后 → `running`
- `running` 收到“学习”请求 → `collecting`；学习中遇到“停机” → 立刻停机（日志 warning“采集已被停机命令中止，需要重新发起”）
- 机器检出异常 → `alert`（打 `[状态] running → alert (score=... threshold=...)`），本趟暂停，等人裁决
    - 误报按“复机” → 归档到误报目录，回 `running`
    - 确实有问题按“停机” → 归档到停机目录、亮红灯，回 `stop`
    - `stop` 状态下收到除“复机”以外的信号，全部忽略
- 处理完瑕疵按“复机” → 关灯、重建检测任务，回 `running`

## worker 通知（只有两种）

- `collect_done`：采集正常完成，系统自动回检测
- `task_error`：一切任务错误（启动失败 / 运行崩溃 / 收尾失败共用），具体中文原因在 payload 里，系统回 `idle`

## 面对意外的日志

dispatcher 层记状态后果。全部是 warning / error 级，永远显示：

| 级别 | 日志 | 来源函数 | 什么意外 |
| --- | --- | --- | --- |
| error | `任务出错，设备回到未检测: {原因}` | `_read_notes()` | worker 报 `task_error` |
| warning | `采集已被停机命令中止，需要重新发起` | `_handle_event()` 停机分支 | 学习中被停机 |
| warning | `采集中收到复机命令，忽略` | `_handle_event()` 复机分支 | 学习中按复机（无效操作） |
| warning | `当前状态 {phase}，忽略采集请求` | `_handle_event()` 学习分支 | 非 `running` 档收到学习请求 |
| debug | `[红外] 本趟已暂停，忽略出发` | `inspect.on_event()` | 异常暂停期间车又触发出发位 |

注意：`[状态] running → alert (score=...)` **不是意外**，是正常检测结果，只是用了醒目的状态行；带 raw/peak/耗时明细的那条已降为 DEBUG。

兜底动作只有三种：**忽略**（无效命令 / 时机不对）、**回 idle**（起不来 / 崩了）、**丢弃**（`stop`/`collecting` 期间的过期结论）。原则：宁可停下等人工，绝不带病检测、绝不卡死在中间状态。

## 指示灯说明

| 指示灯状态 | 含义说明 |
| --- | --- |
| 绿灯常亮 | 设备检测中（`running`） |
| 绿灯闪烁 | 设备学习中（`collecting`） |
| 红灯常亮 | 设备停机（`stop`） |
| 红灯闪烁 | 发现瑕疵（`alert`，等裁决） |
| 不亮 | 未检测（`idle`，按复机重试） |

报警器（PIN15）与灯独立：停机拉高响铃，复机拉低。

### worker 的工作流程

```python
# main.py
worker.switch("inspect")  # 默认进入检测模式

# run_worker.py
# ---- 线程主体 ----
    def run(self):
        logger.info("推理线程已启动")
        while True:
            command, payload = self._next_command()
            if command == "shutdown":
                self._close_task()
                break
            try:
                if command == "switch":
                    self._switch(payload) # 在这里处理指令
                elif command == "event":
                    self._forward_event(payload)
                elif command == "resume":
                    self._resume()
                self._tick_if_due()
            except Exception as exc:
                # 最后防线：连命令处理都兜不住时报一次 task_error 再退出线程
                logger.exception("推理线程异常，线程退出")
                self._fail(exc)
                break
        logger.info("推理线程已退出")
 
TASKS: dict[str, type[Task]] = {"inspect": InspectTask, "collect": CollectTask}

# ---- 指令处理 ----
    def _switch(self, name):
        self._close_task()
        if name is None:
            logger.debug("任务已关闭，返回未检测")
            return

        try:
            task = TASKS[name](self.config, self.root) # 进入 InspectTask
            opened = task.build()
        except Exception as exc:
            logger.exception("%s 任务启动失败", name)
            self._set_note("task_error", f"启动失败（相机/BPU 加载不出来）: {exc}")
            return
        if not opened:
            self._set_note("task_error", f"{name} 启动条件不满足（相机/BPU 未就绪）")
            return

        self.task = task
        self.task_name = task.name
        self.task_kind = name
        self.next_tick = time.monotonic()
        logger.info("已切换到 %s 任务", task.name)
```

&nbsp;

### InspectTask AND CollectTask
