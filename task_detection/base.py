"""板端任务契约：检测/采集两个任务共用的接口基类。

生命周期：build() 成功后 active() 才可能为 True；worker 通过
on_event() 转发位置事件，按 frame_interval 周期调 decide()，
close() 负责释放相机/BPU 等硬件。

返回值约定：
- on_event 返回 True 表示任务自行结束（如采集满趟数），worker 会
  调 close()，并在采集任务下调 finish() 收尾；
- decide 返回 dict 表示一条结论（含 score/threshold 等），None 表示
  本周期没有结论。

resume/finish 是可选钩子，基类默认无动作，任务按需覆写。
"""

from pathlib import Path

from config import Config


class Task:
    """任务接口基类，仅承载契约与类型标注，不含具体逻辑。"""

    name: str = ""

    def __init__(self, config: Config, root: Path):
        self.config = config
        self.root = root

    def build(self) -> bool:
        """创建任务所需资源；返回 False 表示条件不满足（如相机、BPU 未就绪），不抛异常。"""
        raise NotImplementedError

    def on_event(self, event: str) -> bool:
        """转发位置事件（出发/到达）；返回 True 表示任务结束。"""
        raise NotImplementedError

    def active(self) -> bool:
        """当前是否处于工作状态；False 时 worker 跳过 decide。"""
        raise NotImplementedError

    def decide(self) -> dict | None:
        """执行一个工作周期；dict 为一条结论，None 表示本周期无结论。"""
        raise NotImplementedError

    def close(self) -> None:
        """释放相机/BPU 等硬件；调用后任务不可再使用。"""
        raise NotImplementedError

    def resume(self) -> None:
        """恢复被暂停的工作（可选钩子，仅检测任务覆写）。"""

    def finish(self) -> None:
        """任务结束后的收尾（可选钩子，仅采集任务覆写，如写 manifest）。"""
