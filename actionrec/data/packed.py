"""把逐视频的特征缓存打包成一个连续数组文件，训练时用内存映射读取。

CLIP 全部帧缓存有约 49 万帧，全部读进进程内存要 750 MB。打包后训练只映射文件：
用到的页由系统按需读入，算作文件缓存，内存紧张时系统可直接丢弃，不计入进程占用。

    <缓存目录>/packed/
        features.npy    float16 [总帧数, D]  已 L2 归一化，按 manifest 顺序拼接
        frame_idx.npy   int64   [总帧数]     每一行在原视频中的帧号
        motion.npy      float32 [总帧数]     每一行所在帧的运动强度
        num_total.npy   int64   [视频数]     每个视频的原始总帧数
        offsets.npy     int64   [视频数 + 1] 第 i 个视频占 offsets[i]:offsets[i+1] 行
        info.json       来源缓存的生成时间与视频列表摘要；对不上时自动重新打包

打包结果是由逐视频文件派生的，可以随时删掉重建；逐视频文件仍然是唯一的数据来源。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch.nn.functional as F

from actionrec.data import cache


def _digest(video_ids: list[str]) -> str:
    return hashlib.sha1("\n".join(video_ids).encode()).hexdigest()


def _info(cache_dir: Path, video_ids: list[str]) -> dict:
    meta = cache.read_meta(cache_dir)
    return {"source_created": meta.get("created"), "frames": meta["frames"],
            "num_videos": len(video_ids), "video_ids_sha1": _digest(video_ids)}


def is_fresh(cache_dir: Path, video_ids: list[str]) -> bool:
    path = Path(cache_dir) / "packed" / "info.json"
    return path.exists() and json.loads(path.read_text()) == _info(cache_dir, video_ids)


def pack(cache_dir: Path, video_ids: list[str]) -> Path:
    """逐个读视频文件写进预分配的映射数组，打包过程本身也只占很少内存。"""
    cache_dir = Path(cache_dir)
    lengths = []
    for vid in video_ids:
        item = cache.load_video(cache_dir, vid)
        lengths.append(len(item.frame_idx))
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    dim = int(cache.read_meta(cache_dir)["dim"])

    tmp = cache_dir / "packed.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    feats = np.lib.format.open_memmap(tmp / "features.npy", mode="w+", dtype=np.float16, shape=(int(offsets[-1]), dim))
    frame_idx = np.empty(offsets[-1], dtype=np.int64)
    motion = np.empty(offsets[-1], dtype=np.float32)
    num_total = np.empty(len(video_ids), dtype=np.int64)
    for i, vid in enumerate(video_ids):
        item = cache.load_video(cache_dir, vid)
        a, b = offsets[i], offsets[i + 1]
        feats[a:b] = F.normalize(item.features.float(), dim=-1).half().numpy()
        frame_idx[a:b] = item.frame_idx
        motion[a:b] = item.motion[item.frame_idx]
        num_total[i] = item.num_total
    feats.flush()
    del feats
    for name, arr in [("frame_idx", frame_idx), ("motion", motion), ("num_total", num_total), ("offsets", offsets)]:
        np.save(tmp / f"{name}.npy", arr)
    (tmp / "info.json").write_text(json.dumps(_info(cache_dir, video_ids), ensure_ascii=False, indent=2))

    out = cache_dir / "packed"
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    return out


class Packed:
    """打包结果的只读视图。features 是内存映射，其余数组很小，直接读入。"""

    def __init__(self, cache_dir: Path, video_ids: list[str]):
        cache_dir = Path(cache_dir)
        if not is_fresh(cache_dir, video_ids):
            print(f"打包特征缓存 {cache_dir}（只在首次或缓存更新后进行）")
            pack(cache_dir, video_ids)
        d = cache_dir / "packed"
        self.features = np.load(d / "features.npy", mmap_mode="r")
        self.frame_idx = np.load(d / "frame_idx.npy")
        self.motion = np.load(d / "motion.npy")
        self.num_total = np.load(d / "num_total.npy")
        self.offsets = np.load(d / "offsets.npy")
        self.row = {vid: i for i, vid in enumerate(video_ids)}
