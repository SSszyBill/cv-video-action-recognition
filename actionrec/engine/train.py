"""训练与预测（骨干冻结，只训练融合模块和分类头）。"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from actionrec.config import RunConfig
from actionrec.data.store import FeatureStore
from actionrec.models import VideoClassifier


def split_train_val(labels: torch.Tensor, val_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """从训练集里按类别分层留出验证集。划分固定（种子 0），不随实验种子变化。"""
    all_ids = np.arange(len(labels))
    if val_fraction <= 0:
        return all_ids, np.array([], dtype=np.int64)
    rng = np.random.default_rng(0)
    val_ids = []
    for c in labels.unique().tolist():
        ids = all_ids[(labels == c).numpy()]
        val_ids.extend(rng.permutation(ids)[: max(1, round(len(ids) * val_fraction))])
    val_ids = np.sort(np.array(val_ids))
    return np.setdiff1d(all_ids, val_ids), val_ids


@torch.no_grad()
def predict(model, store: FeatureStore, ids, cfg: RunConfig, device) -> tuple[np.ndarray, np.ndarray]:
    """返回 (预测类别, 预测置信度)。测试时采样是确定性的，每个视频只取一个视图。"""
    model.eval()
    rng = np.random.default_rng(0)
    preds, confs = [], []
    for i in range(0, len(ids), cfg.batch_size):
        b = store.batch(ids[i : i + cfg.batch_size], cfg.sampler, cfg.num_frames, train=False, rng=rng)
        prob = model(b.x.to(device), b.times.to(device)).softmax(dim=-1)
        conf, pred = prob.max(dim=-1)
        preds.append(pred.cpu())
        confs.append(conf.cpu())
    return torch.cat(preds).numpy(), torch.cat(confs).numpy()


def train(cfg: RunConfig, seed: int, store: FeatureStore, device) -> tuple[VideoClassifier, np.ndarray, float]:
    """训练一个模型，返回 (模型, 验证集下标, 训练秒数)。"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_ids, val_ids = split_train_val(store.labels, cfg.val_fraction)

    model = VideoClassifier(store.dim, len(store.classes), cfg.num_frames, cfg.fusion, cfg.fusion_args).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    start = time.time()
    for _ in range(cfg.epochs):
        model.train()
        order = rng.permutation(train_ids)
        for i in range(0, len(order), cfg.batch_size):
            b = store.batch(order[i : i + cfg.batch_size], cfg.sampler, cfg.num_frames, train=True, rng=rng)
            loss = F.cross_entropy(model(b.x.to(device), b.times.to(device)), b.y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return model, val_ids, time.time() - start
