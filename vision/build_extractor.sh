#!/bin/bash
set -e

current_dir="$(cd "$(dirname "$0")" && pwd)"

g++ \
  -std=c++17 \
  -O2 \
  -Wl,-unresolved-symbols=ignore-in-shared-libs \
  "$current_dir/hb_feature_extractor.cpp" \
  -o "$current_dir/hb_feature_extractor" \
  -ldnn \
  -lpthread \
  -lrt \
  -ldl

echo "已生成: $current_dir/hb_feature_extractor"
