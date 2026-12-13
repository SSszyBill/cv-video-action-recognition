"""Content-only attention, invariant to frame order."""
from torch import nn

from actionrec.models.base import FUSIONS, Fusion


@FUSIONS.register("attention")
class AttentionPool(Fusion):
    def __init__(self, dim, num_frames, *, hidden=64):
        super().__init__(dim, num_frames)
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1, bias=False))

    def forward(self, x, times):
        return (self.score(x).softmax(dim=1) * x).sum(dim=1)
