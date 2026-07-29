# Huahong Vision Pipeline

主程序负责设备事件、正常样本学习、PatchCore 异常检测和结果上报。

## 目录

```text
main.py                 主流程、运行参数和数据路径
vision/                 布面判断、学习、特征提取和异常检测
models/                 BPU 模型和当前 memory bank
data/normal_images/     本次学习拍摄的正常图片
data/defect_images/     检测生成的异常热力图
hardware/               GPIO、限位器和报警灯
rdk_server/             本地状态及上报服务
camera/                 相机预览和采集调试工具
tools/                  PatchCore 和服务器验证工具
scripts/                开机自启脚本
docs/                   部署说明
```

## 启动

首次运行或修改 C++ 后先编译：

```bash
bash vision/build_extractor.sh
```

然后启动主程序：

```bash
python3 main.py
```

## 检测流程

```text
摄像头画面
  -> 布面 mask
  -> 320x180 模型输入
  -> 常驻 BPU ResNet18 提取 layer2/layer3
  -> PatchCore 920 个局部特征
  -> 与 10% normal memory bank 做最近邻评分
  -> 正常帧不落盘
  -> 异常帧生成热力叠加图并上报
```

C++ 提取器在检测器启动时加载一次模型，每张图片完成后释放本次 BPU task，停机、
学习或程序退出时才关闭。不要同时从多个线程调用同一个提取器。

## 学习流程

学习请求到达后，主程序释放检测摄像头并清空 `data/normal_images/`。左限位开始
保存 `320x180` 正常布面图片，右限位停止。累计达到 60 张后建立新的
`models/current_memory_bank.npz`，然后重新启动检测器。新 bank 完整写入前不会覆盖
旧 bank，因此学习失败时仍可继续使用上一次结果。

## 调试工具

常用相机和服务器工具：

```bash
python3 tools/run_tools.py
```

PatchCore 验证命令见 `tools/PATCHCORE.md`。
