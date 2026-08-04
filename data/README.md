# Data

该目录保存运行过程中产生的图片数据，不包含模型程序和本地服务数据库。

## normal_training_images

通过布面占比筛选后，实际用于建立 `models/current_memory_bank.npz` 的正常图片。

```text
normal_0000.png
masks/normal_0000.png
```

图片和 mask 必须同名。白色 mask 表示参与建库的真实布面，黑色区域不参与特征库和阈值计算。收到新的学习请求时，该目录会被清空并重新生成。

## learning_inspection_images

保存两趟学习过程的现场检查图片，便于确认布面位置、边界模式和采集时序。

```text
trip_01/frame_0000_全布.png
trip_02/frame_0000_直线边界.png
```

这些图片不直接进入 normal bank。收到新的学习请求时会清空旧内容。

## anomaly_images

```text
anomaly_images/
├── 待确认/YYYY-MM-DD/       刚检测到异常、等待停机或复机分类
├── 停机/YYYY-MM-DD/         确认为真实异常
├── 误报/YYYY-MM-DD/         操作员复机后判定为误报
└── 布面太少测试/YYYY-MM-DD/ 布面不足时保存的原画面/区域叠加二联图
```

停机和误报目录最终保留原图、`320x180` 图和三联诊断图。待确认目录中的上传图在分类完成后删除。布面太少测试功能由 `main.py` 中的独立函数调用控制，不需要时可注释该调用。
