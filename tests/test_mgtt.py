import pytest
import torch

from actionrec.models.fusions.mgtt import MGTT


@pytest.mark.parametrize(
    "variant", ["norm", "mlp", "norm_mlp", "direct", "global", "adaptive", "appearance", "no_position"]
)
def test_variants(variant):
    torch.manual_seed(1)
    model = MGTT(32, 8, variant=variant).eval()
    x = torch.randn(3, 8, 32)
    t = torch.linspace(0, 1, 8).expand(3, -1)
    y = model(x, t)
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if variant == "no_position":
        torch.testing.assert_close(y, model(x.flip(1), t), atol=1e-5, rtol=1e-5)
    elif variant != "appearance":
        static = x[:, :1].expand_as(x)
        delta, _ = model.residual(static, model.proj(static))
        assert torch.count_nonzero(delta) == 0
    assert model(x[:, :1], t[:, :1]).shape == (3, 128)
