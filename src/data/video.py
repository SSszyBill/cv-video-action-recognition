"""视频解码（调用系统 ffmpeg）与帧间运动强度计算。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


def decode_frames(path: str | Path, size: int = 224, stride: int = 1, max_frames: int = 0) -> np.ndarray:
    """解码整段视频，返回 uint8 数组 [T, size, size, 3]（RGB）。

    每帧先把短边缩放到 size（双三次插值）再中心裁剪，与 CLIP 的标准预处理一致。
    stride > 1 时每隔 stride 帧取一帧；max_frames > 0 时再均匀抽到至多 max_frames 帧。
    """
    vf = f"scale={size}:{size}:force_original_aspect_ratio=increase:flags=bicubic,crop={size}:{size}"
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", vf, "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    frame_bytes = size * size * 3
    num_frames = len(proc.stdout) // frame_bytes
    if num_frames == 0:
        raise RuntimeError(f"解码失败: {path}\n{proc.stderr.decode(errors='replace')[:500]}")

    frames = np.frombuffer(proc.stdout, dtype=np.uint8, count=num_frames * frame_bytes)
    frames = frames.reshape(num_frames, size, size, 3)
    if stride > 1:
        frames = frames[::stride]
    if max_frames > 0 and len(frames) > max_frames:
        keep = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
        frames = frames[keep]
    return frames


def motion_scores(frames: np.ndarray) -> np.ndarray:
    """每帧的运动强度：与前一帧的灰度平均绝对差，返回 float32 [T]。

    第一帧没有前一帧，沿用第二帧的值。供运动引导采样使用。
    """
    num_frames = len(frames)
    if num_frames < 2:
        return np.zeros(num_frames, dtype=np.float32)
    gray = frames[:, ::4, ::4].astype(np.float32).mean(axis=-1)
    diff = np.abs(gray[1:] - gray[:-1]).mean(axis=(1, 2))
    return np.concatenate([diff[:1], diff]).astype(np.float32)
