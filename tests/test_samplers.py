"""采样器的基本性质。"""

import numpy as np
import pytest

from actionrec.sampling.samplers import SAMPLERS, needs_features, sample_indices


def test_shape_range_order():
    rng = np.random.default_rng(0)
    for name in SAMPLERS:
        for num_total in [1, 2, 5, 17, 100, 400]:
            motion = rng.random(num_total).astype(np.float32)
            feats = rng.normal(size=(num_total, 8)).astype(np.float32)
            for num_frames in [1, 2, 4, 8, 16]:
                for train in [True, False]:
                    idx = sample_indices(name, num_total, num_frames, train, rng, motion=motion, feats=feats)
                    assert idx.shape == (num_frames,), (name, num_total, num_frames)
                    assert idx.min() >= 0 and idx.max() < num_total, (name, num_total, num_frames, idx)
                    assert (np.diff(idx) >= 0).all(), (name, num_total, num_frames, idx)


def test_eval_is_deterministic():
    motion = np.random.default_rng(1).random(90).astype(np.float32)
    feats = np.random.default_rng(1).normal(size=(90, 8)).astype(np.float32)
    for name in SAMPLERS:
        a = sample_indices(name, 90, 8, False, np.random.default_rng(1), motion=motion, feats=feats)
        b = sample_indices(name, 90, 8, False, np.random.default_rng(2), motion=motion, feats=feats)
        assert (a == b).all(), name


def test_uniform_covers_video():
    idx = sample_indices("uniform", 80, 8, False, np.random.default_rng(0))
    assert idx.tolist() == [5, 15, 25, 35, 45, 55, 65, 75]


def test_dense_is_contiguous_and_centered():
    idx = sample_indices("dense", 100, 8, False, np.random.default_rng(0))
    assert (np.diff(idx) == 2).all() and idx[0] == 42


def test_motion_follows_motion():
    # 运动全部集中在后半段时，取的帧也应全部落在后半段
    motion = np.concatenate([np.zeros(50), np.ones(50)])
    idx = sample_indices("motion", 100, 8, False, np.random.default_rng(0), motion=motion)
    assert idx.min() >= 49, idx
    # 运动均匀时应接近均匀采样
    flat = sample_indices("motion", 80, 8, False, np.random.default_rng(0), motion=np.ones(80))
    uni = sample_indices("uniform", 80, 8, False, np.random.default_rng(0))
    assert np.abs(flat - uni).max() <= 1, (flat, uni)


def _three_scenes(lengths=(60, 10, 30)):
    """三段内容不同的"镜头"，每段内部特征几乎相同。"""
    rng = np.random.default_rng(0)
    centers = np.eye(8)[:3] * 5
    return np.concatenate([c + 0.01 * rng.normal(size=(n, 8)) for c, n in zip(centers, lengths)]).astype(np.float32)


def scene_of(idx, lengths=(60, 10, 30)):
    return np.searchsorted(np.cumsum(lengths), idx, side="right")


def test_content_samplers_need_features():
    for name in ["diverse", "kmeans", "semantic"]:
        assert needs_features(name)
        with pytest.raises(ValueError):
            sample_indices(name, 50, 4, False, np.random.default_rng(0))
    assert not needs_features("uniform")


def test_diverse_and_kmeans_cover_every_scene():
    # 均匀取 3 帧会漏掉中间只有 10 帧的短镜头；按内容取帧应该三段都取到
    feats = _three_scenes()
    assert set(scene_of(sample_indices("uniform", 100, 3, False, None))) == {0, 2}
    for name in ["diverse", "kmeans"]:
        idx = sample_indices(name, 100, 3, False, np.random.default_rng(0), feats=feats)
        assert set(scene_of(idx)) == {0, 1, 2}, (name, idx)


def test_semantic_follows_feature_change():
    # 前一半特征不变，后一半每帧都在变：语义变化采样应集中在后一半
    rng = np.random.default_rng(0)
    feats = np.concatenate([np.ones((50, 8)), rng.normal(size=(50, 8))]).astype(np.float32)
    idx = sample_indices("semantic", 100, 8, False, rng, feats=feats)
    assert (idx >= 49).sum() >= 7, idx


def test_content_samplers_no_duplicates_when_possible():
    feats = np.ones((20, 8), dtype=np.float32)  # 内容完全相同的静止视频
    for name in ["diverse", "kmeans"]:
        idx = sample_indices(name, 20, 8, False, np.random.default_rng(0), feats=feats)
        assert len(set(idx.tolist())) == 8, (name, idx)
