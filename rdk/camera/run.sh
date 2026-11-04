#!/bin/sh
set -eu
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
exec python3 camera/01_app.py --host 0.0.0.0 --port "${PORT:-5011}" --device "${DEVICE:-/dev/video0}" --width "${WIDTH:-1280}" --height "${HEIGHT:-720}" --fps "${FPS:-30}"
