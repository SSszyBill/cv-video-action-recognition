# 文档索引

| 文档 | 内容 | 谁该读 |
|---|---|---|
| [handoff.md](handoff.md) | **A 的交接**：做完了什么、给 B 和 C 的东西、待办 | 全组，先读这个 |
| [handoff_B.md](handoff_B.md) | **B 的时序融合实验**，含方法、消融、两类错例、结果文件与复现步骤 | C 写报告和选图 |
| [method.md](method.md) | 方法：数据预处理、骨干、帧采样策略、融合、训练与评估协议 | 写报告 Method 部分 |
| [experiments.md](experiments.md) | 骨干与采样实验设置、结果表、分析、局限性 | 写报告 Experiments 部分 |
| [reproduce.md](reproduce.md) | 复现：环境、数据集与模型下载、特征提取、跑实验、常见问题 | 要自己跑的人 |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 代码结构、三个接口、怎么加新方法、协作约定 | 要写代码的人 |

一句话总结：HMDB51 split 1 上，冻结 EmbeddingGemma 2 + 均匀 8 帧 + 平均池化 + 线性头达到 **71.57%**
（CLIP ViT-B/16 同设置 66.32%）。帧数从 1 加到 4 提升 1～4 个点，之后饱和。7 种采样策略里，按语义变化取 4 帧最好（67.50，CLIP 全部帧），但比均匀采样的提升不显著；按特征最远点取帧显著更差（挑到不典型的帧）；k-means 取 4 帧可达到均匀 8 帧的准确率。
固定 Gemma 均匀 8 帧，时序 Transformer 达到 **74.93%**。坐下与站起之间的双向误判从平均每次 22 个降至 5 个，详见 [B 的交接](handoff_B.md)。
