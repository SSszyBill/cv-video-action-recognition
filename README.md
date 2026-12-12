# CV 期末项目：视频动作识别（Topic 08）

比较**帧采样策略**与**时序信息融合策略**对视频动作识别的影响。
数据集 HMDB51（官方 split 1），骨干冻结，只训练融合模块和分类头。
截止日期：2026-12-20，提交 7 页 CVPR 格式报告。

## 流程

```
视频 → 解码全部帧 → 冻结骨干 → 逐帧特征缓存（只做一次）
     → 采样 n 帧 → 时序融合 → 线性分类头 → 51 类
```

特征一次缓存后，换采样策略或融合方式都只需要几分钟，不用重新跑骨干。

## 快速开始

```bash
pip install -r requirements.txt        # 另需系统安装 ffmpeg >= 5.1
bash scripts/download_hmdb51.sh         # 下载并解压 HMDB51，约 2.1 GB
python -m src.data.prepare              # 生成 data/manifest_split1.csv
python -m src.data.extract_features     # 提取并缓存 CLIP ViT-B/16 帧特征
python -m src.train --sampler uniform --num-frames 8 --seeds 0 1 2   # baseline
python -m src.zero_shot                 # 零样本 baseline（不训练）
bash scripts/run_sampling_ablation.sh   # 全部帧采样消融
python -m src.eval.summarize --out results/summary.md   # 汇总成 Markdown 表
```

## 当前结果（HMDB51 split 1 测试集，CLIP ViT-B/16 冻结）

| 方法 | 采样 | 帧数 | top-1 (%) |
|---|---|---|---|
| 零样本（"a video of a person doing {}"） | uniform | 8 | 46.86 |
| mean pool + 线性头（3 个种子） | uniform | 8 | 66.62 ± 0.08 |

**帧采样消融**（mean pool + 线性头，3 个种子，top-1 %）

| 采样 \ 帧数 | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| uniform | 62.40 ± 0.03 | 65.25 ± 0.03 | 66.43 ± 0.08 | 66.62 ± 0.08 | 66.25 ± 0.11 |
| tsn | 63.03 ± 0.36 | 65.42 ± 0.27 | 66.34 ± 0.09 | 66.25 ± 0.11 | 65.99 ± 0.06 |
| dense (stride 2) | 63.22 ± 0.14 | 63.53 ± 0.18 | 64.31 ± 0.14 | 65.82 ± 0.19 | 67.01 ± 0.11 |
| motion | 63.60 ± 0.29 | 65.21 ± 0.22 | 67.08 ± 0.23 | 66.27 ± 0.16 | 66.71 ± 0.03 |

种子只影响线性头的初始化和训练顺序（测试时采样是确定的），所以标准差偏小，
差距在 0.5 个点以内的结论要谨慎。

训练默认值 lr=0.1、30 轮、weight decay=1e-2，是在训练集留出 10% 验证集上
网格搜索选出来的（`--val-fraction 0.1`），没有用测试集调参。完整结果见
`results/summary.md`，逐视频预测在 `results/preds/`，可直接用来画混淆矩阵、找错例。

只做融合方法或分析的同学不需要下载视频和 ffmpeg：拿到 `features/` 和
`data/manifest_split1.csv` 两样东西就能直接跑 `src.train`。

## 目录结构

```
src/
  backbones.py            冻结骨干的注册表（目前是 CLIP ViT-B/16）
  data/prepare.py         读官方划分文件，生成 manifest
  data/video.py           ffmpeg 解码、帧间运动强度
  data/extract_features.py  提取并缓存逐帧特征
  data/feature_store.py   读缓存，按采样策略取批次
  sampling/samplers.py    帧采样策略：uniform / tsn / dense / motion
  models/fusion.py        时序融合模块（baseline: mean）与分类模型
  eval/metrics.py         统一指标、结果表、逐视频预测
  eval/summarize.py       把 results.csv 汇总成均值 ± 标准差表和采样消融矩阵
  train.py                训练与测试
  zero_shot.py            零样本 baseline
scripts/                  下载数据、跑消融
tests/                    采样器测试（python -m tests.test_samplers）
results/                  结果表与图
report/                   CVPR LaTeX 报告
```

`data/`、`features/`、`checkpoints/` 不进仓库。

## 全组约定（改动前先在群里说）

1. **数据划分**：统一使用 HMDB51 官方 split 1（训练 3570、测试 1530），
   以 `data/manifest_split1.csv` 为准，不得自行重新划分。
2. **特征缓存格式**：每个视频一个文件 `features/<backbone>/<class>/<video>.pt`，
   内容是字典：`features` 为 `float16 [T, D]` 的逐帧特征（未归一化），
   `motion` 为 `float32 [T]` 的每帧运动强度。读取统一走 `FeatureStore`。
3. **评估**：数字统一由 `src/eval/metrics.py` 计算。测试时采样是确定性的，
   每个视频一个视图。调超参用 `--val-fraction` 从训练集留验证集，不要用测试集调。
4. **结果记录**：每次运行自动追加到 `results/results.csv`，
   逐视频预测写到 `results/preds/`（做混淆矩阵和失败案例用）。

## 怎么扩展

- **新的融合方式**：在 `src/models/fusion.py` 里写一个 `nn.Module`
  （输入 `[B, n, D]`，输出 `[B, D]`），加 `@register("名字")`，
  然后 `python -m src.train --fusion 名字`。
- **新的采样策略**：在 `src/sampling/samplers.py` 里写一个同签名函数并注册，
  测试时必须是确定性的。
- **新的骨干**：在 `src/backbones.py` 里实现 `encode_image` / `encode_text` 并注册，
  特征会写到 `features/<新骨干名>/`，与已有特征并存。

## 分工

| 成员 | 负责内容 |
|---|---|
| A | 数据管线、特征缓存、baseline、帧采样消融 |
| B | 时序融合创新方法、融合消融 |
| C | 报告撰写、定性分析与失败案例、局限性分析 |

## 协作方式

- 各自在自己的分支上开发，通过 Pull Request 合并到 `main`。
- 提交前确认没有把数据、特征或权重文件加进来。
