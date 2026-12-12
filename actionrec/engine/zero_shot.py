"""零样本分类：不训练，用视频特征与类别文本特征的余弦相似度分类。

要求骨干的图像特征和文本特征在同一空间（CLIP、EmbeddingGemma 2 都满足）。
视频特征 = 采样帧特征（已归一化）的平均，再归一化。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from actionrec.config import RunConfig
from actionrec.data.store import FeatureStore


@torch.no_grad()
def predict_zero_shot(cfg: RunConfig, store: FeatureStore, text: dict) -> tuple[np.ndarray, np.ndarray]:
    """返回 (预测类别, 最高余弦相似度)。"""
    if list(text["classes"]) != store.classes:
        raise ValueError("文本特征的类别顺序与 manifest 不一致，请重新运行特征提取")
    text_emb = F.normalize(text["embeddings"].float(), dim=-1)
    rng = np.random.default_rng(0)
    preds, confs = [], []
    for i in range(0, len(store), 256):
        b = store.batch(np.arange(i, min(i + 256, len(store))), cfg.sampler, cfg.num_frames, train=False, rng=rng)
        sim = F.normalize(b.x.mean(dim=1), dim=-1) @ text_emb.T
        conf, pred = sim.max(dim=-1)
        preds.append(pred)
        confs.append(conf)
    return torch.cat(preds).numpy(), torch.cat(confs).numpy()
