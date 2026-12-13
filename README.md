# CV 期末项目：视频动作识别（Topic 08）

比较**帧采样策略**与**时序信息融合策略**对视频动作识别的影响。
数据集 HMDB51（官方 split 1），骨干冻结（CLIP ViT-B/16、EmbeddingGemma 2），只训练融合模块和分类头。
截止日期：2026-12-20，提交 7 页 CVPR 格式报告。

**文档在 [docs/](docs/README.md)**：交接说明（先读）、方法、实验与分析、复现方式（含数据集和模型下载）、代码架构。

**写报告先看** [A 的数据与采样实验](docs/experiments.md) 和 [B 的时序融合交接](docs/handoff_B.md)。固定 Gemma 均匀 8 帧后，平均池化为 71.57%，单层时序 Transformer 为 **74.93%**。运动门控没有进一步超过调优后的 Transformer。B 的文档含消融、逐视频案例和复现命令。[实验汇总 CSV](results/mgtt_summary.csv) · [时序融合权重](https://github.com/SSszyBill/cv-video-action-recognition/releases/tag/fusion-weights-v1)

## 流程

```
视频 → 冻结骨干 → 帧特征缓存（只做一次）
     → 采样 n 帧 → 时序融合 → 线性分类头 → 51 类
```

特征缓存一次后，换采样策略或融合方式只需几十秒一次运行，不用重新跑骨干。

## 安装

```bash
pip install -e ".[clip,dev]"        # 另需系统安装 ffmpeg >= 5.1（只有提取特征时用）
pip install -e ".[gemma]"           # 可选：EmbeddingGemma 2（MediaPipe）
pytest -q                           # 合成数据上的测试，几秒跑完
```

## 从头复现

```bash
bash scripts/download_hmdb51.sh                                  # 下载 HMDB51，约 2.1 GB
python -m actionrec.data.hmdb51                                  # 生成 data/manifest_split1.csv
python -m actionrec.data.extract --backbone clip-vit-b16         # 全部帧，M4 上约 2 小时
python -m actionrec.data.extract --backbone embeddinggemma2-740m # 每视频 16 帧，M4 上约 3 小时
python -m actionrec.run configs/baseline.toml
python -m actionrec.run configs/sampling_ablation.toml
python -m actionrec.run configs/backbone_compare.toml
python -m actionrec.eval.summarize --out results/summary.md
```

EmbeddingGemma 2 的模型文件 `embeddinggemma-2-740m.litertlm` 来自
[litert-community/embeddinggemma-2-740m-litert-lm](https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm)，
放到 `models/` 下或用环境变量 `EMBEDDINGGEMMA2_PATH` 指定。

只做融合方法或分析的同学不需要视频、ffmpeg 和骨干。运行 `bash scripts/download_features.sh`，从
[GitHub Release](https://github.com/liangjianshu/cv-video-action-recognition/releases/tag/features-v1) 下载两个骨干的特征（约 570 MB）和 manifest，就能跑 `actionrec.run`；
只做分析连特征都不需要，读 `results/runs/` 即可。

## 实验与结果

| 配置 | 内容 |
|---|---|
| `configs/baseline.toml` | CLIP 均匀 8 帧：线性探针与零样本 |
| `configs/tune_linear.toml` | 线性探针超参搜索（只看训练集留出的验证集） |
| `configs/sampling_ablation.toml` | 帧采样消融：7 种策略 × 5 档帧数（CLIP 全部帧） |
| `configs/sampling_pool16.toml` | 采样策略复验：两个骨干在相同 16 帧里 |
| `configs/backbone_compare.toml` | CLIP 与 EmbeddingGemma 2 在相同 16 帧上对比 |
| `configs/tune_linear_gemma.toml` | 在 EmbeddingGemma 2 上复查超参（确认共用默认超参是公平的） |

骨干与采样结果见 [results/summary.md](results/summary.md)（由运行记录自动生成）。主要结果（HMDB51 split 1 测试集 top-1 %）：

| 骨干（均匀取 8 帧） | 零样本 | mean pool + 线性头（3 个种子） |
|---|---|---|
| CLIP ViT-B/16 | 46.93 | 66.32 ± 0.21 |
| EmbeddingGemma 2（740M） | 50.33 | **71.57 ± 0.05** |

（两个骨干都只在每视频均匀取的同样 16 帧里采样，即 `pool = 16`；CLIP 在全部帧上的 8 帧结果是 66.62。）

- 帧数：1 → 4 帧提升 1～4 个点，8 帧以后基本饱和。
- 采样（7 种）：CLIP 全部帧上按语义变化取 4 帧最好（67.50），比均匀采样高 1.1 个点但不显著（McNemar p = 0.07～0.21）；按特征最远点取帧显著更差；EmbeddingGemma 2 上 k-means 取 4 帧与均匀 8 帧持平。
- 超参在 CLIP 上用验证集选定；EmbeddingGemma 2 上默认超参的验证集分数与最优只差 0.8 个点（3 个视频），两者共用。
- 局限：验证集从训练集随机留出，HMDB51 很多片段剪自同一源视频，验证分数（约 82%）明显偏乐观，只用于相对比较。

## 分工

| 成员 | 负责内容 | 主要目录 |
|---|---|---|
| A | 数据管线、特征缓存、baseline、帧采样消融、骨干对比 | `actionrec/data`、`sampling`、`backbones` |
| B | 时序融合创新方法、融合消融 | `actionrec/models/fusions` |
| C | 报告撰写、定性分析与失败案例、局限性分析 | `actionrec/eval`、`report/` |
