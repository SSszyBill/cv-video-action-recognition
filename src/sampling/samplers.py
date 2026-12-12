"""帧采样策略：给定视频的总帧数，返回要取的 n 个帧下标（升序）。

所有采样器签名一致，训练时可带随机性，测试时必须是确定性的:
    sampler(num_total, num_frames, train, rng, motion=None) -> np.ndarray[int] (长度 num_frames)

新增策略：写一个同签名的函数，用 @register("名字") 注册即可。
"""

from __future__ import annotations

from typing import Callable

import numpy as np

SAMPLERS: dict[str, Callable] = {}


def register(name: str):
    def deco(fn):
        SAMPLERS[name] = fn
        return fn

    return deco


def _segment_edges(num_total: int, num_frames: int) -> np.ndarray:
    return np.linspace(0, num_total, num_frames + 1)


def _clip(idx: np.ndarray, num_total: int) -> np.ndarray:
    return np.clip(idx.astype(np.int64), 0, num_total - 1)


@register("uniform")
def uniform(num_total, num_frames, train, rng, motion=None):
    """均匀采样：把视频等分成 n 段，取每段的中心帧。训练和测试相同。"""
    edges = _segment_edges(num_total, num_frames)
    return _clip((edges[:-1] + edges[1:]) / 2, num_total)


@register("tsn")
def tsn(num_total, num_frames, train, rng, motion=None):
    """分段随机采样（TSN）：训练时在每段内随机取一帧，测试时取中心帧。"""
    if not train:
        return uniform(num_total, num_frames, train, rng)
    edges = _segment_edges(num_total, num_frames)
    return _clip(edges[:-1] + rng.random(num_frames) * (edges[1:] - edges[:-1]), num_total)


@register("dense")
def dense(num_total, num_frames, train, rng, motion=None, stride: int = 2):
    """密集采样：取一段连续片段（帧间隔 stride）。训练时随机位置，测试时取正中。

    视频太短放不下时自动缩小间隔；仍放不下则重复末尾帧。
    """
    if num_frames > 1:
        stride = max(1, min(stride, (num_total - 1) // (num_frames - 1)))
    span = (num_frames - 1) * stride + 1
    slack = max(num_total - span, 0)
    start = rng.integers(0, slack + 1) if train else slack // 2
    return _clip(start + np.arange(num_frames) * stride, num_total)


@register("motion")
def motion_guided(num_total, num_frames, train, rng, motion=None, beta: float = 0.5):
    """运动引导采样（MGSampler 思路）：运动越剧烈的时间段取帧越密。

    把每帧运动强度的 beta 次方累加成累积分布，在累积分布上均匀取点。
    beta 越小越接近均匀采样。训练时在每个分位区间内随机取点，测试时取区间中点。
    """
    if motion is None:
        raise ValueError("motion 采样器需要每帧的运动强度")
    weights = np.asarray(motion, dtype=np.float64) ** beta + 1e-6
    cdf = np.cumsum(weights) / weights.sum()
    offsets = rng.random(num_frames) if train else np.full(num_frames, 0.5)
    targets = (np.arange(num_frames) + offsets) / num_frames
    return _clip(np.searchsorted(cdf, targets), num_total)


def sample_indices(name, num_total, num_frames, train, rng, motion=None) -> np.ndarray:
    if name not in SAMPLERS:
        raise KeyError(f"未知采样器 {name!r}，可选: {sorted(SAMPLERS)}")
    if num_total < 1 or num_frames < 1:
        raise ValueError(f"帧数必须为正: num_total={num_total}, num_frames={num_frames}")
    return SAMPLERS[name](num_total, num_frames, train, rng, motion=motion)
