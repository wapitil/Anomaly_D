#!/usr/bin/env bash
set -euo pipefail

SERVICE_NAME="huahong-pipeline"
APP_DIR="/app/huahong/20260601_pipeline"
MAIN_PY="${APP_DIR}/main.py"
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"

if [[ ! -f "${MAIN_PY}" ]]; then
  echo "找不到 ${MAIN_PY}"
  exit 1
fi

bash "${APP_DIR}/vision/build_extractor.sh"

if [[ -x "${APP_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${APP_DIR}/.venv/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi

echo "使用 Python: ${PYTHON_BIN}"

sudo tee "${SERVICE_FILE}" >/dev/null <<EOF
[Unit]
Description=Huahong Vision Pipeline
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${APP_DIR}
Environment=PYTHONUNBUFFERED=1
ExecStart=${PYTHON_BIN} ${MAIN_PY}
Restart=on-failure
RestartSec=5
KillSignal=SIGTERM
TimeoutStopSec=20

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable "${SERVICE_NAME}.service"
sudo systemctl restart "${SERVICE_NAME}.service"

echo "已安装并启动: ${SERVICE_NAME}.service"
echo "查看状态: sudo systemctl status ${SERVICE_NAME}.service"
echo "查看日志: sudo journalctl -u ${SERVICE_NAME}.service -f"
