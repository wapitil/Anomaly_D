# Huahong Vision Pipeline

本项目运行在 RDK 设备上，负责布面学习、PatchCore 异常检测、硬件报警、停机/复机处理，以及向总服务端上报异常。

## 生产入口

```bash
cd /app/huahong/20260601_pipeline   # 仓库根
python3 main.py
```

仓库根 `main.py` 是唯一生产入口，只做装配和收尾。主循环在 `pipeline/dispatch.py`（固定 0.1s 一拍，`step()` 五件事顺序固定：取事件 → 读通知 → 读结论 → 查线程错误 → 心跳），帧处理在 `pipeline/tasks/`（检测、学习两个任务），GPIO 原语在 `pipeline/device.py`。生产运行时不要同时启动摄像头预览、拍照工具或独立 RDK Server，它们会占用相同的摄像头、GPIO 或端口。

## 子模块

| 路径 | 用途 | 重点 |
| --- | --- | --- |
| `pipeline/dispatch.py` | 调度主循环：四阶段状态机、异常裁决、报警灯 | 推理线程只写共享字段，主循环每拍读最新值，没有通知队列 |
| `pipeline/tasks/` | 检测、学习两个任务（build / on_event / decide / close） | 相机和 BPU 只被推理线程触碰 |
| `pipeline/device.py` | GPIO 输入监听、报警继电器 | 出发/到达用双边沿注册 + 回调读电平判方向，引脚 BOARD 编号 |
| `vision/`（仓库根） | 布面识别、BPU 特征提取、学习建库和异常检测 | 与 PC 侧训练共用，详见 `vision/README.md` |
| `data/` | 学习数据、检查图片和异常归档 | 目录名称直接说明数据用途 |
| `models/` | 当前 normal bank、上一版 bank 和 BPU 模型 | 生产程序只依赖这里保留的三个文件 |
| `tools/` | 相机调试台 | 预览/抓拍配对/录制/体检见 `tools/app.py` |
| `scripts/` | systemd 开机自启安装和卸载 | 部署时使用 |
| `docs/` | 板端部署说明和示例图片 | 开机自启见 `rdk/docs/autostart.md` |

`archives/` 是历史手工备份，不被任何生产代码读取。部署新设备时不要复制该目录。

## 数据目录

```text
data/
├── normal/                       通过布面筛选、实际用于建立 normal bank 的图片和 mask
└── anomaly/                      异常、误报、停机和布面不足测试图片
```

详细文件结构和清理规则见 `data/README.md`。

## 学习流程

```text
收到学习请求
  -> 归档当前 bank 为 previous_memory_bank.npz
  -> 释放检测摄像头
  -> 等待车离开出发位
  -> 标定当前布面的颜色阈值和参考颜色
  -> 连续两趟采集
  -> 合格图片进入 data/normal
  -> 建立 current_memory_bank.npz
  -> 重新启动检测器
```

学习图片统一缩放为 `320x180`。只有 mask 内的有效布面 patch 参与建库，背景和补齐的上下文不参与评分。

## 检测流程

```text
车离开出发位
  -> 每 0.5 秒读取一帧
  -> 生成布面 mask
  -> 布面不足：跳过模型检测，按需保存测试二联图
  -> 提取 layer2/layer3 特征
  -> 与 normal bank 做最近邻评分
  -> 超过阈值：保存待确认图片并上报
  -> 收到停机：归档到 data/anomaly/停机
  -> 收到复机：归档到 data/anomaly/误报
```

异常最终保留原图、`320x180` 图和三联诊断图。用于接口上传的压缩框选图只在待确认阶段存在，分类完成后删除。

## 首次部署

BPU C++ 提取器需要编译时运行：

```bash
bash pc/training/build_extractor.sh
```

开机自启安装方法见 `docs/autostart.md`。
