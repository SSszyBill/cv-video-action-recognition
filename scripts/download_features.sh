#!/usr/bin/env bash
# 下载 A 提取好的特征缓存和 manifest（GitHub Release features-v1），下载后即可直接训练，
# 不需要视频、骨干模型或 GPU。
#
# 用法（在仓库根目录运行）:
#   bash scripts/download_features.sh                 # 两个骨干都下载（约 570 MB）
#   bash scripts/download_features.sh clip-vit-b16    # 只下载某一个
#   bash scripts/download_features.sh --force ...     # 覆盖已有的特征目录
#
# 断点续传：中途断了再运行一次即可。每个文件都会校验 SHA-256。
set -euo pipefail

TAG="features-v1"
BASE="${FEATURES_BASE_URL:-https://github.com/liangjianshu/cv-video-action-recognition/releases/download/${TAG}}"
CACHE=".downloads/${TAG}"

sha_of() {
  case "$1" in
    features-clip-vit-b16.tar.gz)         echo 4b154cae35582da9d9ac3c7ecbc3904ffdaa1bf339e068e8d9a922f058272f4c ;;
    features-embeddinggemma2-740m.tar.gz) echo 393844d6035423cd1b9135072d1802f35f4772cc4f083ac4251637e7971c45e0 ;;
    manifest_split1.csv)                  echo 2d9c7e27968b697034b3a012db3ef7c28548863ea77610b905a8d4b9f1bc7743 ;;
    *) echo "未知文件 $1" >&2; return 1 ;;
  esac
}

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

fetch() {  # 下载到 .downloads/ 并校验，已下载且校验通过的直接复用
  local name="$1" out="${CACHE}/$1" want
  want="$(sha_of "$name")"
  mkdir -p "$CACHE"
  if [[ -f "$out" && "$(sha256 "$out")" == "$want" ]]; then
    echo "已下载: $name"
    return
  fi
  echo "下载: $name"
  curl -L --fail --progress-bar --retry 5 --retry-delay 3 -C - -o "$out" "${BASE}/${name}" \
    || curl -L --fail --progress-bar --retry 5 --retry-delay 3 -o "$out" "${BASE}/${name}"
  if [[ "$(sha256 "$out")" != "$want" ]]; then
    rm -f "$out"
    echo "校验失败: $name（已删除，请重新运行）" >&2
    exit 1
  fi
}

[[ -f pyproject.toml && -d actionrec ]] || { echo "请在仓库根目录运行" >&2; exit 1; }

force=0
backbones=()
for arg in "$@"; do
  case "$arg" in
    --force) force=1 ;;
    clip-vit-b16|embeddinggemma2-740m) backbones+=("$arg") ;;
    *) echo "未知参数: $arg（可选: clip-vit-b16 embeddinggemma2-740m --force）" >&2; exit 1 ;;
  esac
done
[[ ${#backbones[@]} -gt 0 ]] || backbones=(clip-vit-b16 embeddinggemma2-740m)

fetch manifest_split1.csv
mkdir -p data
if [[ -f data/manifest_split1.csv ]] && ! cmp -s data/manifest_split1.csv "${CACHE}/manifest_split1.csv"; then
  echo "注意: data/manifest_split1.csv 与发布的版本不同，保留你本地的文件。" >&2
  echo "      特征按发布的 manifest 打包，如训练时报 manifest 对不上，请改用 ${CACHE}/manifest_split1.csv" >&2
else
  cp "${CACHE}/manifest_split1.csv" data/manifest_split1.csv
fi

mkdir -p features
for bb in "${backbones[@]}"; do
  if [[ -e "features/${bb}/meta.json" && $force -eq 0 ]]; then
    echo "跳过 ${bb}: features/${bb} 已存在（加 --force 覆盖）"
    continue
  fi
  fetch "features-${bb}.tar.gz"
  rm -rf "features/${bb}"
  echo "解压: ${bb}"
  tar -xzf "${CACHE}/features-${bb}.tar.gz"
done

echo "完成。试跑: python -m actionrec.run configs/baseline.toml"
echo "确认无误后可以删掉 ${CACHE}/ 节省空间。"
