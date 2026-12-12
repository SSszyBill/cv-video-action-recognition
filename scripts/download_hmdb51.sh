#!/usr/bin/env bash
# 下载 HMDB51 视频（约 2.1 GB）和官方划分文件，解压到 data/ 下。
# 官方地址已失效，这里用 HMDB51 官方主页列出的两个 Hugging Face 镜像。
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/downloads data/hmdb51 data/splits

VIDEOS_URL="https://huggingface.co/datasets/jili5044/hmdb51/resolve/main/hmdb51.zip"
SPLITS_URL="https://huggingface.co/datasets/MichiganNLP/hmdb/resolve/main/test_train_splits.zip"

curl -L -C - --fail -o data/downloads/hmdb51.zip "$VIDEOS_URL"
curl -L -C - --fail -o data/downloads/test_train_splits.zip "$SPLITS_URL"

unzip -q -n data/downloads/hmdb51.zip -d data/hmdb51
unzip -q -n data/downloads/test_train_splits.zip -d data/splits

# 有的镜像里每个类别还是单独的 .rar，需要再解一层
if find data/hmdb51 data/splits -name "*.rar" | grep -q .; then
  command -v 7z >/dev/null || { echo "发现 .rar 文件，请先安装 7z（brew install sevenzip）"; exit 1; }
  find data/hmdb51 data/splits -name "*.rar" -print0 | while IFS= read -r -d '' f; do
    7z x -y -o"$(dirname "$f")" "$f" >/dev/null
  done
fi

echo "视频数: $(find data/hmdb51 -name '*.avi' | wc -l | tr -d ' ')（官方划分 1 用到其中 5100 个）"
echo "下一步: python -m src.data.prepare"
