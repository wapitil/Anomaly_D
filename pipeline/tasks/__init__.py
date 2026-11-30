"""任务接口：build / on_event / active / decide / close，可选 finish。

任务只由推理线程调用；相机和 BPU 同一时刻只被一个任务占用。
"""
