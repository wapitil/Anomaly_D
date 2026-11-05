"""生产流水线：唯一持有相机的工作线程。

- worker.py  PipelineWorker：一个线程，按命令在检测/学习两种模式间切换；
- detector.py DetectionMode：检测模式（0.5s 节拍 → VisionDetector）；
- learning.py LearningMode：学习模式（出发到到达两趟采集 → 重建 normal bank）。

检测和学习互斥、永不同时运行，所以不需要相机仲裁：切换模式的命令在
同一个线程里按 FIFO 执行，旧模式先释放相机，新模式再打开。
"""
