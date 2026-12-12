#!/usr/bin/env bash
# 下载 HMDB51 视频（约 2.1 GB）和官方划分文件，校验 SHA-256 后解压到 data/ 下。
# 官方地址已失效，这里用 HMDB51 官方主页列出的两个 Hugging Face 镜像。
# 用多连接分段下载（scripts/fetch.py），中断后重跑会从断点继续。
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/downloads data/hmdb51 data/splits
PY="${PYTHON:-python3}"

"$PY" -u scripts/fetch.py \
  "https://huggingface.co/datasets/jili5044/hmdb51/resolve/main/hmdb51.zip" \
  data/downloads/hmdb51.zip --size 2117581749 \
  --sha256 fd9a7ee3d1486ebe522bcbb15af645973d61f2620f6cfaf0ed6a9102ab3ac606
"$PY" -u scripts/fetch.py \
  "https://huggingface.co/datasets/MichiganNLP/hmdb/resolve/main/test_train_splits.zip" \
  data/downloads/test_train_splits.zip --size 222848 --workers 1 \
  --sha256 12df0053bd9d570817edb10d2299030f43646969d5d42ff40200249b45ab2efa

unzip -q -n data/downloads/hmdb51.zip -d data/hmdb51
unzip -q -n data/downloads/test_train_splits.zip -d data/splits

# 有的镜像里每个类别还是单独的 .rar，需要再解一层
if find data/hmdb51 data/splits -name "*.rar" | grep -q .; then
  command -v 7z >/dev/null || { echo "发现 .rar 文件，请先安装 7z（brew install sevenzip）"; exit 1; }
  find data/hmdb51 data/splits -name "*.rar" -print0 | while IFS= read -r -d '' f; do
    7z x -y -o"$(dirname "$f")" "$f" >/dev/null
  done
fi

# 这个镜像缺了 split 1 要用的 71 个视频，从完整版镜像里按需补齐（约 23 MB）
"$PY" -u scripts/fill_missing_videos.py

echo "视频数: $(find data/hmdb51 -name '*.avi' | wc -l | tr -d ' ')（官方划分 1 用到其中 5100 个）"
echo "下一步: python -m actionrec.data.hmdb51"
