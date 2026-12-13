"""Mean appearance plus nonlinearly encoded signed frame differences."""
import torch
from torch import nn

from actionrec.models.base import FUSIONS, Fusion


@FUSIONS.register("difference")
class DifferencePool(Fusion):
    def __init__(self, dim, num_frames, *, hidden=64):
        super().__init__(dim, num_frames)
        self.motion = nn.Sequential(nn.Linear(dim, hidden, bias=False), nn.Tanh())
        self.out_dim = dim + hidden

    def forward(self, x, times):
        delta = x[:, 1:] - x[:, :-1] if x.size(1) > 1 else torch.zeros_like(x)
        return torch.cat([x.mean(1), self.motion(delta).mean(1)], dim=-1)
