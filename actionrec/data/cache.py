"""特征缓存的读写。这是"提取"和"训练"两个阶段之间唯一的接口。

目录结构 features/<骨干名>/:
    meta.json                 提取设置：骨干、维度、缓存了哪些帧、权重版本等
    text_classes.pt           类别文本特征（零样本用）: classes, prompts, embeddings
    <类别>/<视频名>.pt         每个视频一个文件，字典:
        features   float16 [K, D]  K 个帧的特征（未归一化）
        frame_idx  int64   [K]     这 K 帧在原视频中的帧号（升序，短视频可能有重复）
        motion     float32 [T]     原视频每一帧的运动强度（T = 原视频总帧数）

frames="all" 时 K = T、frame_idx = 0..T-1；frames="uniform:16" 时 K = 16。
第一版缓存没有 frame_idx 字段，读取时按全部帧处理。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from actionrec.utils import save_atomic, write_text_atomic

FORMAT_VERSION = 2


@dataclass
class VideoFeatures:
    features: torch.Tensor  # float16 [K, D]
    frame_idx: np.ndarray  # int64 [K]
    motion: np.ndarray  # float32 [T]

    @property
    def num_total(self) -> int:
        return len(self.motion)


def video_path(cache_dir: Path, video_id: str) -> Path:
    return Path(cache_dir) / f"{video_id}.pt"


def save_video(cache_dir: Path, video_id: str, item: VideoFeatures) -> None:
    save_atomic(
        {
            "features": item.features.half(),
            "frame_idx": torch.from_numpy(np.asarray(item.frame_idx, dtype=np.int64)),
            "motion": torch.from_numpy(np.asarray(item.motion, dtype=np.float32)),
        },
        video_path(cache_dir, video_id),
    )


def load_video(cache_dir: Path, video_id: str) -> VideoFeatures:
    raw = torch.load(video_path(cache_dir, video_id), map_location="cpu")
    motion = raw["motion"].numpy()
    if "frame_idx" in raw:
        frame_idx = raw["frame_idx"].numpy()
    else:  # 第一版缓存：全部帧
        frame_idx = np.arange(len(raw["features"]), dtype=np.int64)
    return VideoFeatures(raw["features"], frame_idx, motion)


def parse_frames(spec: str) -> tuple[str, int]:
    """'all' -> ('all', 0)；'uniform:16' -> ('uniform', 16)。"""
    if spec == "all":
        return "all", 0
    kind, _, k = spec.partition(":")
    if kind != "uniform" or not k.isdigit() or int(k) < 1:
        raise ValueError(f"无法识别的帧选择 {spec!r}，应为 'all' 或 'uniform:K'")
    return kind, int(k)


def read_meta(cache_dir: Path) -> dict:
    path = Path(cache_dir) / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} 不存在：请先运行 python -m actionrec.data.extract --backbone <骨干名>")
    return json.loads(path.read_text(encoding="utf-8"))


def write_meta(cache_dir: Path, meta: dict) -> None:
    write_text_atomic(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", Path(cache_dir) / "meta.json")


def save_text(cache_dir: Path, classes: list[str], prompts: list[str], embeddings: np.ndarray) -> None:
    save_atomic(
        {"classes": classes, "prompts": prompts, "embeddings": torch.from_numpy(np.asarray(embeddings))},
        Path(cache_dir) / "text_classes.pt",
    )


def load_text(cache_dir: Path) -> dict:
    path = Path(cache_dir) / "text_classes.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} 不存在：请先运行特征提取")
    return torch.load(path, map_location="cpu")
