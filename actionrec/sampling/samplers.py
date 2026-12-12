"""帧采样策略：给定视频的总帧数，返回要取的 n 个帧下标（升序）。

所有采样器签名一致，训练时可带随机性，测试时必须是确定性的:
    sampler(num_total, num_frames, train, rng, motion=None, feats=None) -> np.ndarray[int] (长度 num_frames)

两类策略:
  - 按时间位置: uniform / tsn / dense / motion（motion 用像素级运动强度）
  - 按内容（需要帧特征 feats [T, D]，用 @content_based 标记）: diverse / kmeans / semantic。
    它们训练和测试取同样的帧（与 uniform 一样是确定性的），FeatureStore 会把选出的下标缓存起来，
    每个视频只算一次。

新增策略：写一个同签名的函数，用 @register("名字") 注册即可。
"""

from __future__ import annotations

import numpy as np

from actionrec.registry import Registry

SAMPLERS = Registry("采样器")
register = SAMPLERS.register


def _segment_edges(num_total: int, num_frames: int) -> np.ndarray:
    return np.linspace(0, num_total, num_frames + 1)


def _clip(idx: np.ndarray, num_total: int) -> np.ndarray:
    return np.clip(idx.astype(np.int64), 0, num_total - 1)


@register("uniform")
def uniform(num_total, num_frames, train, rng, motion=None, feats=None):
    """均匀采样：把视频等分成 n 段，取每段的中心帧。训练和测试相同。"""
    edges = _segment_edges(num_total, num_frames)
    return _clip((edges[:-1] + edges[1:]) / 2, num_total)


@register("tsn")
def tsn(num_total, num_frames, train, rng, motion=None, feats=None):
    """分段随机采样（TSN）：训练时在每段内随机取一帧，测试时取中心帧。"""
    if not train:
        return uniform(num_total, num_frames, train, rng)
    edges = _segment_edges(num_total, num_frames)
    return _clip(edges[:-1] + rng.random(num_frames) * (edges[1:] - edges[:-1]), num_total)


@register("dense")
def dense(num_total, num_frames, train, rng, motion=None, feats=None, stride: int = 2):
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
def motion_guided(num_total, num_frames, train, rng, motion=None, feats=None, beta: float = 0.5):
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


# ---------------------------------------------------------------- 按内容选帧


def content_based(fn):
    """标记需要帧特征的采样器。"""
    fn.needs_features = True
    return fn


def needs_features(name: str) -> bool:
    return getattr(SAMPLERS.get(name), "needs_features", False)


def _unit(feats, name: str) -> np.ndarray:
    if feats is None:
        raise ValueError(f"{name} 采样器需要帧特征 feats")
    f = np.asarray(feats, dtype=np.float32)
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8)


def _fill(chosen, num_total: int, num_frames: int) -> np.ndarray:
    """去重后不足 n 帧（视频太短或内容重复）时，用均匀位置补齐。"""
    out = list(dict.fromkeys(int(i) for i in chosen))
    for i in uniform(num_total, max(num_frames, num_total), False, None):
        if len(out) >= num_frames:
            break
        if int(i) not in out:
            out.append(int(i))
    return np.sort(np.array(out[:num_frames], dtype=np.int64))


@register("diverse")
@content_based
def diverse(num_total, num_frames, train, rng, motion=None, feats=None):
    """特征多样性采样（k-center 贪心 / 最远点采样，参见 Sener & Savarese, ICLR 2018）。

    第一帧取最接近视频平均特征的帧（最有代表性），之后每次加入与已选帧的最小余弦距离最大的帧，
    让选出的帧在语义上尽量互不重复。
    """
    f = _unit(feats, "diverse")
    if num_frames >= num_total:
        return uniform(num_total, num_frames, train, rng)
    chosen = [int(np.argmax(f @ f.mean(axis=0)))]
    dist = 1.0 - f @ f[chosen[0]]
    for _ in range(num_frames - 1):
        dist[chosen] = -1.0
        nxt = int(np.argmax(dist))
        if dist[nxt] <= 1e-6:  # 剩下的帧与已选帧几乎相同
            break
        chosen.append(nxt)
        dist = np.minimum(dist, 1.0 - f @ f[nxt])
    return _fill(chosen, num_total, num_frames)


@register("kmeans")
@content_based
def kmeans_keyframes(num_total, num_frames, train, rng, motion=None, feats=None, iters: int = 10):
    """聚类关键帧（参见 Zhuang et al., ICIP 1998）：帧特征按余弦相似度聚成 n 类，每类取离中心最近的帧。

    用均匀位置的帧初始化聚类中心，结果确定、且偏向覆盖整段视频。
    """
    f = _unit(feats, "kmeans")
    if num_frames >= num_total:
        return uniform(num_total, num_frames, train, rng)
    centers = f[uniform(num_total, num_frames, False, None)].copy()
    for _ in range(iters):
        assign = np.argmax(f @ centers.T, axis=1)
        new = centers.copy()
        for k in range(num_frames):
            members = f[assign == k]
            if len(members):
                c = members.mean(axis=0)
                new[k] = c / max(np.linalg.norm(c), 1e-8)
        if np.allclose(new, centers):
            break
        centers = new
    assign = np.argmax(f @ centers.T, axis=1)
    sim = f @ centers.T
    chosen = []
    for k in range(num_frames):
        members = np.flatnonzero(assign == k)
        if len(members):
            chosen.append(int(members[np.argmax(sim[members, k])]))
    return _fill(chosen, num_total, num_frames)


@register("semantic")
@content_based
def semantic_change(num_total, num_frames, train, rng, motion=None, feats=None, beta: float = 0.5):
    """语义变化引导采样：与 motion 相同的累积分布取点，但"变化量"用相邻帧特征的余弦距离，
    而不是像素差。镜头平移、抖动这类像素变化大但语义不变的情况不会被当成动作。
    """
    f = _unit(feats, "semantic")
    if num_total < 2:
        return uniform(num_total, num_frames, train, rng)
    change = np.clip(1.0 - np.sum(f[1:] * f[:-1], axis=1), 0.0, None)
    change = np.concatenate([change[:1], change])
    return motion_guided(num_total, num_frames, False, rng, motion=change, beta=beta)


def sample_indices(name, num_total, num_frames, train, rng, motion=None, feats=None) -> np.ndarray:
    if num_total < 1 or num_frames < 1:
        raise ValueError(f"帧数必须为正: num_total={num_total}, num_frames={num_frames}")
    return SAMPLERS.get(name)(num_total, num_frames, train, rng, motion=motion, feats=feats)
