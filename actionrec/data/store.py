"""读特征缓存，并按采样策略取批次。

特征通过 actionrec/data/packed.py 的打包文件做内存映射，不整体读进进程内存
（CLIP 全部帧缓存约 49 万帧，整体读入要 750 MB）。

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

from actionrec.data import cache
from actionrec.data.hmdb51 import read_manifest
from actionrec.data.packed import Packed, is_fresh
from actionrec.sampling.samplers import needs_features, sample_indices, uniform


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
        all_ids = [r["video_id"] for r in all_rows]
        # 只有打包文件（例如从 Release 下载的特征）也能用；打包过期时才需要逐视频文件来重建
        if not is_fresh(cache_dir, all_ids):
            missing = [v for v in all_ids if not cache.video_path(cache_dir, v).exists()]
            if missing:
                raise FileNotFoundError(
                    f"{cache_dir} 缺 {len(missing)} 个视频的特征（例如 {missing[:3]}），且没有与 manifest 对得上的打包文件。"
                    "请运行 scripts/download_features.sh 下载，或用 actionrec.data.extract 提取"
                )

        packed = Packed(cache_dir, all_ids)
        self._features = packed.features  # 内存映射 float16 [总帧数, D]
        # 每个视频可采样的帧在打包数组里的行号；时间和运动强度很小，直接放内存
        self._row_ids: list[np.ndarray] = []
        self.times: list[np.ndarray] = []
        self.motion: list[np.ndarray] = []
        for row in self.rows:
            g = packed.row[row["video_id"]]
            start, end = packed.offsets[g], packed.offsets[g + 1]
            num_total = int(packed.num_total[g])
            if pool and kind == "all":
                ids = start + uniform(num_total, pool, False, None)
            else:
                ids = np.arange(start, end)
            self._row_ids.append(ids)
            self.times.append((packed.frame_idx[ids] / max(num_total - 1, 1)).astype(np.float32))
            self.motion.append(packed.motion[ids])

        self.subset = subset
        self.pool = pool
        self.video_ids = [r["video_id"] for r in self.rows]
        self.labels = torch.tensor([r["label"] for r in self.rows])
        self.classes = sorted({r["class"] for r in all_rows})
        self.dim = int(self.meta["dim"])
        # 按内容选帧的采样器是确定性的，每个 (采样器, 帧数, 视频) 只算一次
        self._content_cache: dict[tuple[str, int, int], np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def num_frames(self, i: int) -> int:
        """第 i 个视频可供采样的帧数。"""
        return len(self._row_ids[i])

    def video_features(self, i: int) -> np.ndarray:
        """第 i 个视频可供采样的全部帧特征，float16 [K, D]（已归一化）。"""
        return np.asarray(self._features[self._row_ids[i]])

    def batch(self, ids, sampler: str, num_frames: int, train: bool, rng: np.random.Generator) -> Batch:
        picks, ts = [], []
        content = needs_features(sampler)
        for i in ids:
            if content:
                key = (sampler, num_frames, int(i))
                if key not in self._content_cache:
                    self._content_cache[key] = sample_indices(
                        sampler, len(self._row_ids[i]), num_frames, False, rng,
                        motion=self.motion[i], feats=self.video_features(i))
                idx = self._content_cache[key]
            else:
                idx = sample_indices(sampler, len(self._row_ids[i]), num_frames, train, rng, motion=self.motion[i])
            picks.append(self._row_ids[i][idx])
            ts.append(self.times[i][idx])
        # 一次性从映射文件里取出整个批次需要的行
        x = np.asarray(self._features[np.concatenate(picks)], dtype=np.float32)
        return Batch(
            x=torch.from_numpy(x.reshape(len(picks), num_frames, -1)),
            times=torch.from_numpy(np.stack(ts)),
            y=self.labels[torch.as_tensor(np.asarray(ids))],
        )
