"""时序融合模块与分类模型。

融合模块把 [B, n, D] 的帧特征变成 [B, D] 的视频特征。baseline 是平均池化。
新增融合方式（B 的工作）：写一个 nn.Module，构造函数接收 dim，用 @register("名字") 注册，
训练时用 --fusion 名字 选择。
"""

from __future__ import annotations

import torch
from torch import nn

FUSIONS: dict[str, type[nn.Module]] = {}


def register(name: str):
    def deco(cls):
        FUSIONS[name] = cls
        return cls

    return deco


@register("mean")
class MeanPool(nn.Module):
    """Baseline：对帧特征取平均，不建模时序。"""

    def __init__(self, dim: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1)


class VideoClassifier(nn.Module):
    """时序融合 + 线性分类头。输入是冻结骨干的帧特征 [B, n, D]。"""

    def __init__(self, dim: int, num_classes: int, fusion: str = "mean"):
        super().__init__()
        if fusion not in FUSIONS:
            raise KeyError(f"未知融合方式 {fusion!r}，可选: {sorted(FUSIONS)}")
        self.fusion = FUSIONS[fusion](dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.fusion(x))
