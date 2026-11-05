# Huahong Vision Pipeline

本项目运行在 RDK 设备上，负责布面学习、PatchCore 异常检测、硬件报警、停机/复机处理，以及向总服务端上报异常。

## 生产入口

```bash
cd /app/huahong/20260601_pipeline   # 仓库根
python3 rdk/main.py
```

`rdk/main.py` 是唯一生产入口。它启动本地 RDK Server、监听 GPIO 事件，并协调学习、检测、报警和图片归档。生产运行时不要同时启动摄像头预览、拍照工具或独立 RDK Server，它们会占用相同的摄像头、GPIO 或端口。

## 子模块

| 路径 | 用途 | 重点 |
| --- | --- | --- |
| `core/vision/`（仓库根） | 布面识别、BPU 特征提取、学习建库和异常检测 | 与 PC 侧训练共用，详见 `core/vision/README.md` |
| `hardware/` | GPIO 输入监听、报警继电器和三色灯 | 所有引脚使用 BOARD 编号 |
| `rdk_server/` | 本地状态、设备登记、异常上报、总服务端命令轮询 | 生产时由 `main.py` 在同一进程启动 |
| `data/` | 学习数据、检查图片和异常归档 | 目录名称直接说明数据用途 |
| `models/` | 当前 normal bank、上一版 bank 和 BPU 模型 | 生产程序只依赖这里保留的三个文件 |
| `camera/` | 摄像头预览和独立采集 | 仅用于现场调试和校准数据采集 |
| `tools/` | 日常联调菜单和相机调试台 | 菜单见 `run_tools.py`，相机调试/录制/体检见 `tools/app.py` |
| `scripts/` | systemd 开机自启安装和卸载 | 部署时使用 |
| `docs/` | 板端部署说明和示例图片 | 开机自启见 `rdk/docs/autostart.md` |

`archives/` 是历史手工备份，不被任何生产代码读取。部署新设备时不要复制该目录。

## 数据目录

```text
data/
├── normal_training_images/       通过布面筛选、实际用于建立 normal bank 的图片和 mask
├── learning_inspection_images/   两趟学习期间保存的现场检查图片，不参与建库
└── anomaly_images/               异常、误报、停机和布面不足测试图片
```

详细文件结构和清理规则见 `data/README.md`。

## 学习流程

```text
收到学习请求
  -> 归档当前 bank 为 previous_memory_bank.npz
  -> 释放检测摄像头
  -> 等待开始限位
  -> 标定当前布面的颜色阈值和参考颜色
  -> 连续两趟采集
  -> 布面不足的图片只进入检查目录
  -> 合格图片进入 normal_training_images
  -> 建立 current_memory_bank.npz
  -> 重新启动检测器
```

学习图片统一缩放为 `320x180`。只有 mask 内的有效布面 patch 参与建库，背景和补齐的上下文不参与评分。

## 检测流程

```text
开始限位
  -> 每 0.5 秒读取一帧
  -> 生成布面 mask
  -> 布面不足：跳过模型检测，按需保存测试二联图
  -> 提取 layer2/layer3 特征
  -> 与 normal bank 做最近邻评分
  -> 超过阈值：保存待确认图片并上报
  -> 收到停机：归档到 anomaly_images/停机
  -> 收到复机：归档到 anomaly_images/误报
```

异常最终保留原图、`320x180` 图和三联诊断图。用于接口上传的压缩框选图只在待确认阶段存在，分类完成后删除。

## 日常联调

```bash
python3 rdk/tools/run_tools.py
```

菜单可启动相机调试台、独立采图、临时 RDK Server、测试异常上报和状态检查。生产主程序启动前应退出菜单。

## 首次部署

BPU C++ 提取器需要编译时运行：

```bash
bash pc/training/build_extractor.sh
```

开机自启安装方法见 `docs/autostart.md`。
