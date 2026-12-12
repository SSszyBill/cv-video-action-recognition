"""把缓存的帧特征读进内存，并按采样策略取批次。

采样在"缓存里的帧"上进行：全部帧缓存时就是在原视频上采样；EmbeddingGemma 这类
只缓存 16 帧的骨干，采样器是在这 16 帧里再挑 n 帧。

pool=K 把全部帧的缓存限制到均匀取的 K 帧（与 extract --frames uniform:K 取到的帧
完全相同），用来让不同骨干在同样的帧上比较。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from actionrec.data import cache
from actionrec.data.hmdb51 import read_manifest
from actionrec.sampling.samplers import sample_indices, uniform


@dataclass
class Batch:
    x: torch.Tensor  # float32 [B, n, D]，每帧已 L2 归一化
    times: torch.Tensor  # float32 [B, n]，每帧在原视频中的相对时间 0~1（时间感知的融合可以用）
    y: torch.Tensor  # int64 [B]


class FeatureStore:
    """一个子集（train 或 test）的全部视频特征。"""

    def __init__(self, cache_dir: str | Path, manifest: str | Path, subset: str, pool: int = 0):
        cache_dir = Path(cache_dir)
        self.meta = cache.read_meta(cache_dir)
        kind, cached_k = cache.parse_frames(self.meta["frames"])
        if pool and kind != "all" and pool != cached_k:
            raise ValueError(f"缓存只有每视频 {cached_k} 帧（{self.meta['frames']}），不能取 pool={pool}")

        all_rows = read_manifest(manifest)
        self.rows = [r for r in all_rows if r["subset"] == subset]
        if not self.rows:
            raise ValueError(f"manifest 里没有 subset={subset!r} 的视频")
        missing = [r["video_id"] for r in self.rows if not cache.video_path(cache_dir, r["video_id"]).exists()]
        if missing:
            raise FileNotFoundError(
                f"{cache_dir} 缺 {len(missing)} 个视频的特征（例如 {missing[:3]}），请先运行 actionrec.data.extract"
            )

        self.features: list[torch.Tensor] = []
        self.times: list[np.ndarray] = []
        self.motion: list[np.ndarray] = []
        for row in self.rows:
            item = cache.load_video(cache_dir, row["video_id"])
            feats, frame_idx = item.features, item.frame_idx
            if pool and kind == "all":
                frame_idx = uniform(item.num_total, pool, False, None)
                feats = feats[torch.from_numpy(frame_idx)]
            self.features.append(F.normalize(feats.float(), dim=-1).half())
            self.times.append((frame_idx / max(item.num_total - 1, 1)).astype(np.float32))
            self.motion.append(item.motion[frame_idx])

        self.subset = subset
        self.pool = pool
        self.video_ids = [r["video_id"] for r in self.rows]
        self.labels = torch.tensor([r["label"] for r in self.rows])
        self.classes = sorted({r["class"] for r in all_rows})
        self.dim = int(self.meta["dim"])

    def __len__(self) -> int:
        return len(self.rows)

    def batch(self, ids, sampler: str, num_frames: int, train: bool, rng: np.random.Generator) -> Batch:
        xs, ts = [], []
        for i in ids:
            idx = sample_indices(sampler, len(self.features[i]), num_frames, train, rng, motion=self.motion[i])
            xs.append(self.features[i][torch.from_numpy(idx)])
            ts.append(self.times[i][idx])
        return Batch(
            x=torch.stack(xs).float(),
            times=torch.from_numpy(np.stack(ts)),
            y=self.labels[torch.as_tensor(np.asarray(ids))],
        )
