# Scripts

该目录负责把 `main.py` 配置为 systemd 开机自启服务。

```bash
sudo bash scripts/install_autostart.sh
sudo bash scripts/disable_autostart.sh
```

`install_autostart.sh` 创建并启动服务；`disable_autostart.sh` 停止服务并取消开机启动。具体服务名、日志检查和部署步骤见 `docs/autostart.md`。
