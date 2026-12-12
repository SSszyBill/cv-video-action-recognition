"""Baseline：对帧特征取平均，不建模时序。"""

from __future__ import annotations

import torch

from actionrec.models.base import FUSIONS, Fusion


@FUSIONS.register("mean")
class MeanPool(Fusion):
    def forward(self, x: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1)
