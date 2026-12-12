# 复现

按本文从零开始，可以得到 [experiments.md](experiments.md) 里的全部数字。
只做融合方法或分析的同学，可以跳过视频下载和特征提取，见"捷径"一节。

## 0. 我们的环境（参考）

| 项 | 版本 |
|---|---|
| 机器 | MacBook Pro，Apple M4，16 GB 内存 |
| Python | 3.13.9（要求 ≥ 3.11，用到了标准库 tomllib） |
| PyTorch | 2.9.1（MPS 后端） |
| open_clip_torch | 4.3.0 |
| MediaPipe | 1.1.0（仅 EmbeddingGemma 2 需要） |
| numpy | 2.3.5 |
| ffmpeg | 9.0.2（要求 ≥ 5.1，用到了 `-fps_mode`） |

在 CUDA 或 CPU 上也能跑，代码会自动选设备（cuda → mps → cpu）。

## 1. 安装

```bash
git clone https://github.com/liangjianshu/cv-video-action-recognition.git
cd cv-video-action-recognition
python -m venv .venv && source .venv/bin/activate
pip install -e ".[clip,dev]"          # 核心依赖 + CLIP + 测试工具
pip install -e ".[gemma]"             # 可选：EmbeddingGemma 2（MediaPipe）
brew install ffmpeg                    # 或用系统包管理器安装，只有提取特征时需要
pytest -q                              # 合成数据上的测试，应全部通过
```

## 2. 数据集：HMDB51

HMDB51 官方主页上的下载链接已经失效，我们改用官方主页列出的 Hugging Face 镜像。脚本会校验 SHA-256，并支持断点续传：

```bash
bash scripts/download_hmdb51.sh
python -m actionrec.data.hmdb51        # 生成 data/manifest_split1.csv
```

脚本做了这几件事：

| 步骤 | 来源 | 大小 | 校验 |
|---|---|---|---|
| 视频 | `huggingface.co/datasets/jili5044/hmdb51` 的 `hmdb51.zip` | 2,117,581,749 字节 | SHA-256 `fd9a7ee3…ac606` |
| 官方划分文件 | `huggingface.co/datasets/MichiganNLP/hmdb` 的 `test_train_splits.zip` | 222,848 字节 | SHA-256 `12df0053…a2efa` |
| 补齐缺失视频 | 同一仓库的完整版 `hmdb51_org.zip`（4.2 GB），只按字节范围取缺的那几个 | 约 23 MB | 逐个 CRC32 |

- 第一个镜像缺 95 个视频，其中 71 个是 split 1 要用的。`scripts/fill_missing_videos.py` 只读完整版 zip 末尾的文件目录，再逐个下载缺的视频，不用下载整个 4.2 GB。
- 补齐的视频放在 `data/hmdb51/extra/`。
- 生成 manifest 时会检查数量。正确的结果是 51 类，训练 3570、测试 1530。

## 3. 模型

### CLIP ViT-B/16

首次提取特征时由 open_clip 自动下载，不需要手动操作：

- 模型配置是 `ViT-B-16-quickgelu`，预训练权重是 `openai`。
- 权重来自 Hugging Face 的 `timm/vit_base_patch16_clip_224.openai`，文件 `open_clip_model.safetensors`，598,516,980 字节。
- 下载过一次后，设置 `HF_HUB_OFFLINE=1` 就可以离线运行。

### EmbeddingGemma 2（740M）

需要手动下载 LiteRT-LM 格式的模型文件：

| 项 | 值 |
|---|---|
| 仓库 | [litert-community/embeddinggemma-2-740m-litert-lm](https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm) |
| 版本 | revision `24d962e906c7d332c6428e71c9676855024569e2` |
| 文件 | `embeddinggemma-2-740m.litertlm`，484,622,336 字节 |
| SHA-256 | `e7a8a2204b91e0f96e92960e84a09a89212e1633dcb7575a9bf3378b4df77f4c` |
| 许可 | Gemma 使用条款。若 Hugging Face 要求，先登录并在模型页面接受条款 |

```bash
pip install -U huggingface_hub
huggingface-cli download litert-community/embeddinggemma-2-740m-litert-lm embeddinggemma-2-740m.litertlm \
    --revision 24d962e906c7d332c6428e71c9676855024569e2 --local-dir models
```

- 模型文件放在 `models/embeddinggemma-2-740m.litertlm`，或用环境变量 `EMBEDDINGGEMMA2_PATH` 指向它。
- 加载时会校验 SHA-256，版本不同时只给警告，但特征可能和组里其他人的对不上。
- 首次加载时，XNNPack 会在 `~/.cache/actionrec/xnnpack` 生成约 380 MB 的权重缓存。

## 4. 提取特征

```bash
python -m actionrec.data.extract --backbone clip-vit-b16           # 全部帧，M4 上约 2 小时，缓存约 500 MB
python -m actionrec.data.extract --backbone embeddinggemma2-740m   # 每视频 16 帧，M4 上约 3 小时，缓存约 140 MB
```

- **断点续传**：中断后直接重跑同一条命令，已提取的视频会跳过。
- **设置保护**：提取设置写在 `features/<骨干>/meta.json` 里。设置和已有缓存不一致时（换了权重、帧数、精度）会直接报错，防止混在一起。
- **内存**：CLIP 提取约 1 GB，EmbeddingGemma 2 提取约 1.3 GB。两个提取不要同时跑。
- **打包**：训练首次读某个骨干的缓存时，会自动打包成 `features/<骨干>/packed/`，之后做内存映射读取，一次训练进程约 400 MB。

## 5. 跑实验

```bash
python -m actionrec.run configs/baseline.toml            # 4 次运行，几十秒
python -m actionrec.run configs/tune_linear.toml         # 28 次，几分钟
python -m actionrec.run configs/sampling_ablation.toml   # 105 次，约 15 分钟
python -m actionrec.run configs/sampling_pool16.toml     # 144 次，约 10 分钟（需要两个骨干的缓存）
python -m actionrec.run configs/backbone_compare.toml    # 40 次，约 2 分钟（需要两个骨干的缓存）
python -m actionrec.run configs/tune_linear_gemma.toml   # 28 次，约 2 分钟
python -m actionrec.eval.summarize --out results/summary.md
```

- `--dry-run` 只列出将要运行的配置，`--resume` 跳过已有记录。
- `--set key=value` 可以临时改参数，例如 `--set num_frames=4`。

**预期结果**：在同一台机器上，数字逐位一致。我们重构前后重跑过，完全相同。换了硬件或库版本，可能有 ±0.2 个点左右的浮动。

| 检查点 | 预期 top-1 |
|---|---|
| baseline，线性头，种子 0 | 66.54 |
| baseline，零样本 | 46.86 |
| backbone_compare，EmbeddingGemma 2，8 帧，线性头 | 71.57 ± 0.05 |

## 6. 捷径：不下载视频

- **只做融合方法（B）**：运行下面的脚本，从 [GitHub Release `features-v1`](https://github.com/liangjianshu/cv-video-action-recognition/releases/tag/features-v1) 下载特征和 manifest，就能直接跑 `actionrec.run`。不需要 ffmpeg、视频和骨干模型。

  ```bash
  bash scripts/download_features.sh                  # 两个骨干，约 570 MB
  bash scripts/download_features.sh clip-vit-b16     # 只要一个也可以
  ```

  脚本会校验 SHA-256、支持断点续传，解压到 `features/<骨干>/`（只含 `meta.json`、`text_classes.pt` 和打包好的 `packed/`，没有逐视频文件），并把 manifest 放到 `data/manifest_split1.csv`。下载的特征与 A 本地的完全一致：baseline 和骨干对比的 seed 0 结果逐位相同（66.54 / 46.86 / 71.57 / 50.33）。
- 用下载的特征时，**不要自己重新生成 manifest**（如果你也下了视频）：特征按发布的 manifest 打包，视频顺序或数量不同会报错。
- **只做分析（C）**：git 里的 `results/runs/` 已经包含全部运行记录和逐视频预测，用 `load_records()` / `load_predictions()` 读取即可。需要视频文件名对应的原始视频时再下载数据集。

## 7. 常见问题

| 现象 | 原因与解决 |
|---|---|
| 程序读文件时卡住、CPU 0%；或 git 报 `pack ... far too short` | macOS 的 iCloud"优化存储"把桌面或文稿里的文件移到了云端。把项目放在不同步的目录（如 `~/code`）；或把大目录改名为 `*.nosync` 再建符号链接（本仓库的 `data`、`features`、`.venv`、`models` 就是这样做的）。已被移走的文件可以用 `brctl download <路径>` 取回 |
| CLIP 特征明显不对（零样本远低于 46%） | 用了不带 `-quickgelu` 的配置加载 OpenAI 权重 |
| `ffmpeg: Unrecognized option 'fps_mode'` | ffmpeg 版本低于 5.1 |
| `import mediapipe` 报缺 `cv2` 或 `matplotlib` | 安装 `opencv-python-headless` 和 `matplotlib` |
| 长时间后台任务在约 1 小时后被结束 | 某些运行环境限制后台任务时长。提取支持断点续传，重跑即可；或在自己的终端里用 `nohup` 运行 |
| 提取时报"与本次提取设置不同" | 已有缓存是用别的设置生成的。换一个 `--out` 目录，或删掉旧缓存 |
