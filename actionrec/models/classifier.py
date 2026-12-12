"""融合模块 + 线性分类头。输入是冻结骨干的帧特征。"""

from __future__ import annotations

import torch
from torch import nn

from actionrec.models.base import FUSIONS


class VideoClassifier(nn.Module):
    def __init__(self, dim: int, num_classes: int, num_frames: int, fusion: str = "mean", fusion_args: dict | None = None):
        super().__init__()
        self.fusion = FUSIONS.get(fusion)(dim, num_frames, **(fusion_args or {}))
        self.head = nn.Linear(self.fusion.out_dim, num_classes)

    def forward(self, x: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        return self.head(self.fusion(x, times))
