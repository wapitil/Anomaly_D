#!/usr/bin/env bash
# 部署脚本：版本快照 + rsync 同步到 RDK X5 板端。
# 用法: ./deploy.sh <board 地址>
#   例如: ./deploy.sh wapiti@192.168.1.100
set -euo pipefail

BOARD=${1:-}
DEST=/home/wapiti/Projects/Anomaly_D

if [[ -z "$BOARD" ]]; then
  echo "用法: ./deploy.sh <board 地址>   例如 ./deploy.sh wapiti@192.168.1.100"
  exit 1
fi

cd "$(dirname "$0")"

# 有未提交改动时提示确认；仍可部署，但 VERSION 会带 -dirty 后缀
if [[ -n "$(git status --porcelain)" ]]; then
  echo "警告: 工作区有未提交改动（git status --short 查看）"
  read -r -p "仍要继续部署? [y/N] " ans
  [[ "$ans" == "y" ]] || exit 1
fi

# 版本快照（VERSION 已在 .gitignore，不会弄脏仓库）
git describe --tags --always --dirty > VERSION
echo "本次部署版本: $(cat VERSION)"

rsync -av --delete \
  --exclude ".git" \
  --exclude ".venv" \
  --exclude ".planning" \
  --exclude "backup" \
  --exclude "video" \
  --exclude "docs" \
  --exclude "efficientad/results" \
  --exclude "data/batch_one" \
  --exclude "__pycache__" \
  --exclude "models/*.onnx" \
  ./ "$BOARD:$DEST/"

echo "部署完成。板端启动 main.py 时会打印上面的版本号。"
