# 文档索引

| 文档 | 内容 | 谁该读 |
|---|---|---|
| [handoff.md](handoff.md) | **A 的交接**：做完了什么、给 B 和 C 的东西、待办 | 全组，先读这个 |
| [method.md](method.md) | 方法：数据预处理、骨干、帧采样策略、融合、训练与评估协议 | 写报告 Method 部分 |
| [experiments.md](experiments.md) | 实验设置、全部结果表、分析、局限性 | 写报告 Experiments 部分 |
| [reproduce.md](reproduce.md) | 复现：环境、数据集与模型下载、特征提取、跑实验、常见问题 | 要自己跑的人 |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 代码结构、三个接口、怎么加新方法、协作约定 | 要写代码的人 |

一句话总结：HMDB51 split 1 上，冻结 EmbeddingGemma 2 + 均匀 8 帧 + 平均池化 + 线性头达到 **71.57%**
（CLIP ViT-B/16 同设置 66.32%）。帧数从 1 加到 4 提升 1～4 个点，之后饱和。4 帧以上，除只覆盖很短时间的 dense 外，各采样策略相差不到 0.75 个点。
平均池化不区分帧的先后顺序，"坐下"和"站起来"这类方向相反的动作因此大量混淆，这是时序融合（B）要解决的问题。
