# A 的交接

截至 2026-12-12。负责：数据管线与预处理、baseline、帧采样消融（另外做了骨干对比和代码架构）。

## 已完成

| 内容 | 产出 | 文档 |
|---|---|---|
| 数据：HMDB51 下载（含补齐镜像缺失的 71 个视频）、官方 split 1 manifest | `scripts/`、`actionrec/data/hmdb51.py`、`data/manifest_split1.csv` | [reproduce.md](reproduce.md) §2 |
| 预处理与特征缓存：ffmpeg 解码、运动强度、可续传的提取、提取设置保护、内存映射读取 | `actionrec/data/` | [method.md](method.md) §3、[ARCHITECTURE.md](ARCHITECTURE.md) 接口 1 |
| 两个冻结骨干：CLIP ViT-B/16（全部帧）、EmbeddingGemma 2（每视频 16 帧） | `actionrec/backbones/`，特征在 A 的电脑上 | [method.md](method.md) §4 |
| 7 种帧采样策略：按时间位置的 uniform、tsn、dense、motion；按内容的 diverse、kmeans、semantic | `actionrec/sampling/samplers.py` | [method.md](method.md) §5、§8 |
| Baseline：平均池化 + 线性头、零样本；超参只在验证集上选 | `configs/baseline.toml`、`tune_linear*.toml` | [experiments.md](experiments.md) §1–2 |
| 帧采样消融：7 策略 × 5 档帧数 × 3 种子，含配对显著性检验 | `configs/sampling_ablation.toml` | [experiments.md](experiments.md) §3 |
| 采样复验：两个骨干在相同 16 帧里，6 策略 × 4 档帧数 | `configs/sampling_pool16.toml` | [experiments.md](experiments.md) §5 |
| 骨干对比：相同 16 帧，线性头与零样本 | `configs/backbone_compare.toml` | [experiments.md](experiments.md) §4 |
| 错误分析：逐类别准确率、混淆对、零样本失败类 | — | [experiments.md](experiments.md) §6 |
| 代码架构：配置驱动的实验、每次运行一条 JSON 记录、自动汇总、27 个测试、CI | 整个仓库 | [ARCHITECTURE.md](ARCHITECTURE.md) |

报告中可以直接引用的数字都在 [results/summary.md](../results/summary.md)，每个数字都能追溯到 `results/runs/` 下的记录和对应的代码版本。

## 给 B（时序融合）

**开始前需要**
1. 运行 `bash scripts/download_features.sh`，下载两个骨干的特征和 manifest（约 570 MB，见 [reproduce.md](reproduce.md) §6）。
2. 运行 `pytest -q` 确认环境正常，再跑一次 `python -m actionrec.run configs/baseline.toml`，CLIP 线性头应为 66.62 ± 0.08、零样本 46.86。

**写方法**：在 `actionrec/models/fusions/` 下新建一个文件，接口见 [ARCHITECTURE.md](ARCHITECTURE.md) 接口 2。融合模块能拿到每帧的相对时间 `times`（0～1）。

**跑实验**：复制 `configs/baseline.toml`，改成 `fusion = "你的方法名"`，超参放在 `[fusion_args]`。调参时写 `val_fraction = 0.1`，只看验证集。

**对照组**：用平均池化，在相同骨干、相同帧数下比较。主结果建议用 EmbeddingGemma 2 的 8 帧（71.57 ± 0.05）；CLIP 全部帧上，均匀取 8 帧是 66.62 ± 0.08。

**从实验分析里找到的方向**
- 平均池化与帧的顺序无关，坐下（sit）和站起来（stand）大量互相混淆，stand 只有 22% 的准确率。加入时序顺序的方法，比如带位置编码的 Transformer、时间卷积或 LSTM，应该能明显改善这两类，可以作为定性分析的亮点。
- 帧数到 8 帧后，平均池化就饱和了。好的融合方法应该能从 16 帧里继续获益。
- 两个骨干互补：只要任一个预测对就算对，可以达到 77.65%（单个最好的是 71.57%）。融合两个骨干的特征，是另一个可做的方向。
- 注意：缓存的帧特征已经做过 L2 归一化。线性头需要较大的学习率（0.1）；带归一化层的复杂模型通常要小一些。

## 给 C（报告、定性分析）

- **数据来源**：`from actionrec.engine.records import load_records, load_predictions`。
  - `load_records("results", "backbone_compare")` 返回运行记录列表，里面有配置和指标。
  - `load_predictions(记录)` 返回逐视频的预测：video_id、真实类别、预测类别、是否正确、置信度。
  - 不需要特征文件，也不需要 GPU。
- **报告 Method 部分**：[method.md](method.md) 的第 3～7 节可以直接改写；第 8 节是 related work 素材。
- **报告 Experiments 部分**：[experiments.md](experiments.md) 的表格和分析；第 7 节是 Limitations 素材。
- **建议补充**
  1. 混淆矩阵图（EmbeddingGemma 2，8 帧）。
  2. 帧数—准确率曲线（各采样策略一条线，两个骨干各一张）。
  3. sit/stand 错例的帧截图，可以用 video_id 找到原视频。
  4. 采样策略的主要配对检验（McNemar）已在 experiments.md §3 给出，可以直接引用；如需其他组合，照同样方法计算。

## 待办与开放问题

| 事项 | 状态 | 建议 |
|---|---|---|
| 补充学术界的其他抽帧方法 | **已完成** | 加了 diverse、kmeans、semantic 三种免训练方法，结果见 [experiments.md](experiments.md) §3、§5。没做的方法和原因见 [method.md](method.md) §8 |
| 验证集按源视频分组 | 待决定 | 解决验证分数偏乐观的问题。改了以后两组超参搜索需要重跑（约 10 分钟） |
| split 2、3 | 未做 | 每个划分用到的视频不完全相同，需要先用 `--split 2` 生成 manifest，再对新增的视频续提特征（已提取的会跳过），然后重跑实验 |
| 特征文件分发给 B | **已完成** | 发布在 [GitHub Release `features-v1`](https://github.com/liangjianshu/cv-video-action-recognition/releases/tag/features-v1)，用 `scripts/download_features.sh` 下载 |
| 队友加入 GitHub 仓库 | 待做 | 需要 B 和 C 的 GitHub 用户名 |
| 项目移出 iCloud 同步的目录 | 待做 | 今天已经三次因为文件被移到云端而出错 |
