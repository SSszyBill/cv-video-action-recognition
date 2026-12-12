"""采样器的基本性质检查。运行: python -m tests.test_samplers"""

import numpy as np

from src.sampling.samplers import SAMPLERS, sample_indices


def test_shape_range_order():
    rng = np.random.default_rng(0)
    for name in SAMPLERS:
        for num_total in [1, 2, 5, 17, 100, 400]:
            motion = rng.random(num_total).astype(np.float32)
            for num_frames in [1, 2, 4, 8, 16]:
                for train in [True, False]:
                    idx = sample_indices(name, num_total, num_frames, train, rng, motion=motion)
                    assert idx.shape == (num_frames,), (name, num_total, num_frames)
                    assert idx.min() >= 0 and idx.max() < num_total, (name, num_total, num_frames, idx)
                    assert (np.diff(idx) >= 0).all(), (name, num_total, num_frames, idx)


def test_eval_is_deterministic():
    motion = np.random.default_rng(1).random(90).astype(np.float32)
    for name in SAMPLERS:
        a = sample_indices(name, 90, 8, False, np.random.default_rng(1), motion=motion)
        b = sample_indices(name, 90, 8, False, np.random.default_rng(2), motion=motion)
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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"通过 {name}")
