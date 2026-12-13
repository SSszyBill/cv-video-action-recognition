"""Single temporal encoder layer with continuous relative-time embeddings."""
from torch import nn

from actionrec.models.base import FUSIONS, Fusion


@FUSIONS.register("transformer")
class TemporalTransformer(Fusion):
    def __init__(self, dim, num_frames, *, hidden=128, heads=4, dropout=0.1):
        super().__init__(dim, num_frames)
        self.proj = nn.Linear(dim, hidden)
        self.position = nn.Linear(1, hidden, bias=False)
        self.encoder = nn.TransformerEncoderLayer(
            hidden, heads, 2 * hidden, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.norm = nn.LayerNorm(hidden)
        self.out_dim = hidden

    def forward(self, x, times):
        h = self.proj(x) + 0.1 * self.position(times.unsqueeze(-1) - 0.5)
        return self.norm(self.encoder(h).mean(1))
