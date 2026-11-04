#!/usr/bin/env bash
set -euo pipefail

SERVICE_NAME="huahong-pipeline"
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"

sudo systemctl stop "${SERVICE_NAME}.service" 2>/dev/null || true
sudo systemctl disable "${SERVICE_NAME}.service" 2>/dev/null || true

if [[ -f "${SERVICE_FILE}" ]]; then
  sudo rm -f "${SERVICE_FILE}"
fi

sudo systemctl daemon-reload

echo "已停止并取消自启动: ${SERVICE_NAME}.service"
