"""测试用的小型合成数据集：3 类，每类 6 个训练、3 个测试视频，特征带类别信号。

不需要真实视频、骨干模型或 GPU，CI 上几秒跑完。
"""

from __future__ import annotations

import csv

import numpy as np
import pytest
import torch

from actionrec.data import cache
from actionrec.data.hmdb51 import MANIFEST_FIELDS

CLASSES = ["clap", "jump", "wave"]
DIM = 16


@pytest.fixture
def synthetic(tmp_path):
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(len(CLASSES), DIM)) * 3
    manifest = tmp_path / "manifest.csv"
    features_root = tmp_path / "features"
    cache_dir = features_root / "fake"
    rows = []
    for label, cls in enumerate(CLASSES):
        for k in range(9):
            subset = "train" if k < 6 else "test"
            vid = f"{cls}/{cls}_{k}"
            rows.append({"video_id": vid, "class": cls, "label": label, "subset": subset, "path": f"{vid}.avi"})
            num_total = int(rng.integers(5, 40))
            feats = centers[label] + rng.normal(size=(num_total, DIM))
            cache.save_video(cache_dir, vid, cache.VideoFeatures(
                torch.from_numpy(feats).float(), np.arange(num_total), rng.random(num_total).astype(np.float32)))
    with open(manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    cache.write_meta(cache_dir, {"format_version": 2, "backbone": "fake", "dim": DIM, "frames": "all",
                                 "backbone_meta": {}})
    cache.save_text(cache_dir, CLASSES, CLASSES, centers.astype(np.float32))
    return {"root": tmp_path, "manifest": manifest, "features_root": features_root, "cache_dir": cache_dir}
