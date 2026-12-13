# B 的时序融合实验交接

**建议报告围绕“同样的 8 帧，保留先后顺序有多大用？”展开。** A 的采样实验中，平均池化从 8 帧增至 16 帧只提高 0.04 个百分点。我们固定 8 帧，把平均池化换成带时间编码的单层 Transformer，准确率从 71.57% 提高到 **74.93%**。这 3.36 个百分点包含结构和训练设置的变化。固定学习率后，单独加入时间编码的增益为 **1.83 个百分点**。

正文篇幅有限时，优先放下方主表、时间编码消融和一个成功与一个失败案例。[英文 LaTeX 片段](../report/fusion_B.tex) 可供改写，未与全文合编。自研工作是运动分支、门控变体和配套分析。表现最好的模型是普通时序 Transformer。

## 主表与方法

HMDB51 官方 split 1，训练 3,570 段，测试 1,530 段。冻结 EmbeddingGemma 2，复用 A 的 16 帧候选池，均匀取 8 帧，每帧 768 维，已 L2 归一化。以下均为测试 Top-1 百分比，按种子 0、1、2 报均值 ± 总体标准差。参数含分类头，不含冻结骨干。

| 方法 | Top-1 | 可训练参数 | 实现 |
|---|---:|---:|---|
| 平均池化 | 71.57 ± 0.05 | 39,219 | [逐帧均值](../actionrec/models/fusions/mean.py) |
| 内容注意力 | 70.98 ± 0.19 | 88,499 | [64 维 Tanh 打分，沿时间 softmax 后加权求和](../actionrec/models/fusions/attention.py) |
| 均值拼接帧差 | 67.14 ± 0.11 | 91,635 | [相邻有符号差分经过 64 维 Tanh 映射后取均值，再拼接外观均值](../actionrec/models/fusions/difference.py) |
| 时序 Transformer | **74.93 ± 0.68** | 237,875 | [带连续时间编码的单层编码器](../actionrec/models/fusions/transformer.py) |
| 全局运动门控 | 74.60 ± 0.20 | 336,180 | [所有帧共享一个可学习的标量](../actionrec/models/fusions/mgtt.py) |
| 改进逐帧门控 | 73.90 ± 1.12 | 344,436 | [归一化运动输入和两层 MLP](../actionrec/models/fusions/mgtt.py) |

### 给 C 画方法图

主干为 8 × 768 帧特征 → 线性投影至 128 维 → 加入可选运动残差与时间编码 → 单层 Transformer → 帧均值 → LayerNorm → 51 类线性头。编码器用 4 个注意力头、256 维前馈层、GELU、前置归一化和 0.1 dropout。

设帧特征为 $x_t$，原视频相对时间为 $u_t$。外观 $a_t=W_a x_t+b_a$，时间编码 $p_t=0.1W_p(u_t-0.5)$。运动分支计算 $m_t=W_m(x_t-x_{t-1})$，首帧置零，无偏置。编码器输入为

$$h_t=a_t+p_t+g_t m_t.$$

普通 Transformer 省去运动分支。直接相加取 $g_t=1$，全局门控取共享的 $g_t=\sigma(b)$，逐帧门控对拼接的外观与运动向量做线性打分再取 sigmoid。改进版只对**门控输入**中的运动分量做无仿射 LayerNorm，用 32 维 GELU 隐层打分，残差仍使用原始运动幅度。特征差分近似视觉变化，可能包含镜头和背景变化。

## 消融与证据边界

以下各行学习率都为 **0.0003**。主表中调优后的 Transformer 使用 0.001，不能直接拿它和去时间编码版本计算单组件增益。

| 记录名 | 改变的部分 | Top-1 |
|---|---|---:|
| no_position | 普通 Transformer 去掉时间编码 | 71.59 ± 0.81 |
| matched | 普通 Transformer 保留时间编码 | 73.42 ± 0.40 |
| direct | 加入运动残差 | 74.45 ± 0.61 |
| global | 共享标量门控 | 74.60 ± 0.20 |
| adaptive | 每帧线性门控 | 73.68 ± 0.38 |
| appearance | 与 adaptive 同参数量，差分换成原帧 | 73.97 ± 0.48 |
| norm_mlp | 归一化与非线性门控 | 73.90 ± 1.12 |

全局门控比同学习率普通 Transformer 高 1.18 个百分点，仍低于调优后的普通 Transformer。逐帧门控也未超过等参数外观对照。第二轮针对第一轮观察到的门控变化过小开展，属于探索性分析。仅归一化、仅 MLP、二者组合的最佳**验证**分数为 82.07%、82.35%、83.19%，只有组合进入测试。第 2–8 帧门控值在每个视频内的标准差，跨视频与种子平均后由 0.0029 增至 0.1761，Top-1 只提升 0.22 个百分点。三个种子不足以支持稳定增益的结论。

## 时间顺序与选图

固定时间槽和标签，只翻转帧内容或逐视频独立打乱五次后取均值（随机种子 2026）。反转可能改变动作语义，因此这些是顺序敏感性诊断。各列单位为 %。

| 方法 | 正序 | 反转 | 打乱 | sit | stand |
|---|---:|---:|---:|---:|---:|
| 内容注意力 | 70.98 | 70.98 | 70.98 | 41.11 | 35.56 |
| 均值拼接帧差 | 67.14 | 53.09 | 61.07 | 63.33 | 58.89 |
| 无时间编码 | 71.59 | 71.59 | 71.59 | 28.89 | 27.78 |
| 调优后的 Transformer | 74.93 | 68.39 | 71.42 | 72.22 | 55.56 |
| 改进逐帧门控 | 73.90 | 67.26 | 69.56 | 57.78 | 44.44 |

平均池化的 sit / stand 准确率为 30.00% / 22.22%。这两类各 30 段，双向相互误判合计从平均每次 22 段降至 5 段。以下是种子 0 的事后选例，截图前请对照原视频，避免只凭预测猜测错误原因。

| video_id | 真值 | Mean → Transformer |
|---|---|---|
| sit/CharlieAndTheChocolateFactory_sit_f_nm_np1_fr_med_3 | sit | stand → sit |
| stand/BIG_FISH_stand_u_nm_np1_fr_med_27 | stand | sit → stand |
| sit/AMADEUS_sit_u_nm_np1_fr_med_4 | sit | sit → fencing |
| stand/RETURN_OF_THE_KING_stand_u_cm_np1_fr_med_12 | stand | stand → talk |

## 在仓库里查数

- [均值基线](../results/runs/gemma_repro/) 取 f8 的三份 JSON。其他方法查 [汇总](../results/mgtt_summary.csv)、[逐种子](../results/mgtt_seeds.csv)、[51 类](../results/mgtt_classes.csv)。mutual 是相互误判数，changed 列是预测变化比例，seconds 是训练秒数，不能当推理时间。
- [原门控](../results/mgtt_gates.csv) 与 [改进门控](../results/mgtt_final_gates.csv) 按 seed、video_id 对齐。验证记录见 [对照](../results/fusion_control_validation.json)、[首轮](../results/mgtt_validation.json)、[末轮](../results/mgtt_final_validation.json)。
- [每次运行的 JSON](../results/runs/) 含配置、指标及预测。fusion_controls 对应三个对照，mgtt 是第一轮，mgtt_matched 是同学习率对照，mgtt_final 是最后一轮。只读表格不需权重。按视频取预测需配套 manifest，示例从仓库根目录运行。

```python
from actionrec.engine.records import load_records, load_predictions
r = next(r for r in load_records(experiment="fusion_controls")
         if r["identity"]["fusion"] == "transformer" and r["seed"] == 0)
rows = load_predictions(r)
print(rows[0])
```

## 已训练权重

[下载页](https://github.com/SSszyBill/cv-video-action-recognition/releases/tag/fusion-weights-v1) 位于 B 的 Fork。共 10 个配置 × 3 个种子，逐文件核对 [SHA-256 清单](../results/fusion_weights.csv)。均值基线没有保存权重，汇总表中它的顺序扰动栏留空。只查表、做混淆矩阵无需下载模型。

在仓库根目录运行 `python scripts/download_fusion_weights.py --method transformer --seed 0` 可单独取一份，去掉两个参数可取全部。脚本跳过校验一致的本地文件，校验不符会停止。执行以下示例可直接恢复模型。

```python
import torch
from pathlib import Path
from actionrec.models import VideoClassifier

path = next(Path("checkpoints/fusion_controls").glob("*_transformer_*_s0_*.pt"))
ck = torch.load(path, map_location="cpu", weights_only=True)
c = ck["config"]
model = VideoClassifier(768, 51, c["num_frames"], c["fusion"], c["fusion_args"])
model.load_state_dict(ck["state_dict"])
model.eval()
```

## 复现与限制

沿用 A 的训练协议，AdamW、余弦退火、30 轮、batch 128、权重衰减 0.01。训练集内按类别留 10%（357 段），种子 0 选学习率，正式训练回到完整训练集。验证集与训练集可能共享源视频。所有结论限于 split 1 和当前冻结特征。测试结果已用于提出后续问题，没有独立新测试集验证。

本地使用 Python 3.13.5、PyTorch 2.9.1、NumPy 2.3.5 和 M3 MPS。按 [环境与特征说明](reproduce.md) 准备 Python 及虚拟环境。下列脚本会在本地重建同名结果，建议在干净副本执行。仅做报告分析无需重新训练。下载全部发布权重并准备好特征后，可跳过训练，直接运行最后的分析脚本。

```bash
pip install -e ".[dev]" torch==2.9.1 numpy==2.3.5
bash scripts/download_features.sh embeddinggemma2-740m
python -m actionrec.run configs/backbone_compare.toml --set backbone=embeddinggemma2-740m --set mode=train --set num_frames=8 --set experiment=gemma_repro
python scripts/run_fusion_controls.py
python scripts/run_mgtt.py
python scripts/run_mgtt.py --final
python scripts/analyze_mgtt.py
```
