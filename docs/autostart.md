# 开机自启动

本项目用 `systemd` 管理开机自启动。服务名是：

```text
huahong-pipeline.service
```

服务实际运行的是：

```bash
python3 /app/huahong/20260601_pipeline/main.py
```

## 第一次安装

在每台机器上第一次部署时，必须先执行安装脚本：

```bash
cd /app/huahong/20260601_pipeline
./scripts/install_autostart.sh
```

这个脚本会创建：

```text
/etc/systemd/system/huahong-pipeline.service
```

并执行：

```bash
sudo systemctl enable huahong-pipeline.service
sudo systemctl restart huahong-pipeline.service
```

如果没有执行安装脚本，`systemctl status huahong-pipeline.service` 会提示：

```text
Unit huahong-pipeline.service could not be found.
```

这表示服务还没有安装，不是程序已经启动失败。

## 常用命令

查看程序有没有运行：

```bash
sudo systemctl status huahong-pipeline.service
```

实时查看程序日志：

```bash
sudo journalctl -u huahong-pipeline.service -f
```

退出实时日志查看：

```text
Ctrl + C
```

临时关闭程序：

```bash
sudo systemctl stop huahong-pipeline.service
```

启动程序：

```bash
sudo systemctl start huahong-pipeline.service
```

重新启动程序：

```bash
sudo systemctl restart huahong-pipeline.service
```

## 取消开机自启动

如果想彻底停止并取消开机自启动：

```bash
cd /app/huahong/20260601_pipeline
./scripts/disable_autostart.sh
```

## 排查顺序

1. 先看服务状态：

```bash
sudo systemctl status huahong-pipeline.service
```

2. 如果服务不存在，重新安装：

```bash
cd /app/huahong/20260601_pipeline
./scripts/install_autostart.sh
```

3. 如果服务存在但没有正常运行，看日志：

```bash
sudo journalctl -u huahong-pipeline.service -n 100 --no-pager
```
