"""Motion-gated temporal transformer and matched controls."""

import torch
from torch import nn

from actionrec.models.base import FUSIONS
from actionrec.models.fusions.transformer import TemporalTransformer


@FUSIONS.register("mgtt")
class MGTT(TemporalTransformer):
    def __init__(self, dim, num_frames, *, variant="adaptive", hidden=128, heads=4, dropout=0.1):
        super().__init__(dim, num_frames, hidden=hidden, heads=heads, dropout=dropout)
        self.variant = variant
        if variant == "no_position":
            del self.position
            return
        self.motion = nn.Linear(dim, hidden, bias=False)
        if variant == "global":
            self.logit = nn.Parameter(torch.zeros(()))
        elif variant in ("mlp", "norm_mlp"):
            self.gate = nn.Sequential(nn.Linear(2 * hidden, 32), nn.GELU(), nn.Linear(32, 1))
        elif variant in ("adaptive", "appearance", "norm"):
            self.gate = nn.Linear(2 * hidden, 1)
        elif variant != "direct":
            raise ValueError(variant)

    def residual(self, x, a):
        if self.variant == "appearance":
            source = x
        else:
            source = x - torch.cat([x[:, :1], x[:, :-1]], dim=1)
        m = self.motion(source)
        if self.variant == "direct":
            return m, None
        if self.variant == "global":
            g = self.logit.sigmoid()
        else:
            # Normalize only the gate input so the residual retains motion magnitude.
            gate_m = m
            if self.variant in ("norm", "norm_mlp"):
                gate_m = nn.functional.layer_norm(m, (self.out_dim,))
            g = self.gate(torch.cat([a, gate_m], dim=-1)).sigmoid()
        return g * m, g

    def forward(self, x, times):
        a = self.proj(x)
        if self.variant == "no_position":
            h = a
        else:
            residual, _ = self.residual(x, a)
            h = a + residual + 0.1 * self.position(times.unsqueeze(-1) - 0.5)
        return self.norm(self.encoder(h).mean(1))
