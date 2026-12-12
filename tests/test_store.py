import numpy as np
import pytest
import torch

from actionrec.data import cache
from actionrec.data.extract import select_frames
from actionrec.data.store import FeatureStore
from actionrec.sampling.samplers import uniform


def test_batch_shapes_and_normalization(synthetic):
    store = FeatureStore(synthetic["cache_dir"], synthetic["manifest"], "train")
    assert len(store) == 18 and store.classes == ["clap", "jump", "wave"]
    b = store.batch(np.arange(5), "uniform", 4, train=False, rng=np.random.default_rng(0))
    assert b.x.shape == (5, 4, 16) and b.times.shape == (5, 4) and b.y.shape == (5,)
    assert torch.allclose(b.x.norm(dim=-1), torch.ones(5, 4), atol=1e-2)
    assert (b.times >= 0).all() and (b.times <= 1).all() and (b.times.diff(dim=1) >= 0).all()


def test_pool_matches_sparse_extraction(synthetic):
    """pool=K 在全部帧缓存上取到的帧，必须和 extract --frames uniform:K 缓存的帧完全一样。"""
    store = FeatureStore(synthetic["cache_dir"], synthetic["manifest"], "test", pool=4)
    for vid, feats, times in zip(store.video_ids, store.features, store.times):
        full = cache.load_video(synthetic["cache_dir"], vid)
        idx = select_frames(full.num_total, "uniform:4")
        assert (idx == uniform(full.num_total, 4, False, None)).all()
        ref = torch.nn.functional.normalize(full.features[torch.from_numpy(idx)].float(), dim=-1)
        assert torch.allclose(feats.float(), ref, atol=1e-3)
        assert np.allclose(times, idx / (full.num_total - 1))


def test_sparse_cache_rejects_other_pool(synthetic):
    meta = cache.read_meta(synthetic["cache_dir"])
    cache.write_meta(synthetic["cache_dir"], {**meta, "frames": "uniform:16"})
    with pytest.raises(ValueError):
        FeatureStore(synthetic["cache_dir"], synthetic["manifest"], "test", pool=8)


def test_reads_v1_cache_without_frame_idx(synthetic):
    vid = "clap/clap_0"
    path = cache.video_path(synthetic["cache_dir"], vid)
    raw = torch.load(path)
    torch.save({"features": raw["features"], "motion": raw["motion"]}, path)
    item = cache.load_video(synthetic["cache_dir"], vid)
    assert (item.frame_idx == np.arange(len(raw["features"]))).all()
