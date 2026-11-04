#!/bin/bash
set -e

current_dir="$(cd "$(dirname "$0")" && pwd)"
# 编译产物落在 core/vision/，因为 bpu.py 从这里加载提取器
output_path="$current_dir/../../core/vision/hb_feature_extractor"

g++ \
  -std=c++17 \
  -O2 \
  -Wl,-unresolved-symbols=ignore-in-shared-libs \
  "$current_dir/hb_feature_extractor.cpp" \
  -o "$output_path" \
  -ldnn \
  -lpthread \
  -lrt \
  -ldl

echo "已生成: $output_path"
