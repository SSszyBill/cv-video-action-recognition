"""把缓存的帧特征读进内存，并按采样策略取出 [B, n, D] 的批次。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data.prepare import read_manifest
from src.sampling.samplers import sample_indices


class FeatureStore:
    """一个子集（train 或 test）的全部帧特征。帧特征在读入时做 L2 归一化。"""

    def __init__(self, features_dir: str | Path, manifest: str | Path, subset: str):
        features_dir = Path(features_dir)
        self.rows = [r for r in read_manifest(manifest) if r["subset"] == subset]
        if not self.rows:
            raise ValueError(f"manifest 里没有 subset={subset!r} 的视频")

        self.features: list[torch.Tensor] = []
        self.motion: list[np.ndarray] = []
        missing = []
        for row in self.rows:
            path = features_dir / f"{row['video_id']}.pt"
            if not path.exists():
                missing.append(row["video_id"])
                continue
            item = torch.load(path, map_location="cpu")
            self.features.append(F.normalize(item["features"].float(), dim=-1).half())
            self.motion.append(item["motion"].numpy())
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} 个视频没有特征缓存（例如 {missing[:3]}），请先运行 src.data.extract_features"
            )

        self.video_ids = [r["video_id"] for r in self.rows]
        self.labels = torch.tensor([r["label"] for r in self.rows])
        self.classes = sorted({r["class"] for r in read_manifest(manifest)})
        self.dim = self.features[0].shape[-1]

    def __len__(self) -> int:
        return len(self.rows)

    def batch(self, ids, sampler: str, num_frames: int, train: bool, rng: np.random.Generator):
        """返回 (帧特征 float32 [B, n, D], 标签 [B])。"""
        feats = []
        for i in ids:
            idx = sample_indices(sampler, len(self.features[i]), num_frames, train, rng, motion=self.motion[i])
            feats.append(self.features[i][torch.from_numpy(idx)])
        return torch.stack(feats).float(), self.labels[torch.as_tensor(ids)]
