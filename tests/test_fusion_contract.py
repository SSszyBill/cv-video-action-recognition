"""所有登记过的融合模块都必须满足的接口约定（新增融合方式后自动被检查）。"""

import pytest
import torch

from actionrec.models import FUSIONS, VideoClassifier

DIM, TRAIN_FRAMES = 32, 8


@pytest.mark.parametrize("name", FUSIONS.names())
@pytest.mark.parametrize("n", [1, 3, 8, 16])
def test_output_shape_any_num_frames(name, n):
    # 训练时 8 帧，测试时帧数可以不同（帧数消融），超参都要有默认值
    fusion = FUSIONS.get(name)(DIM, TRAIN_FRAMES).eval()
    x = torch.randn(4, n, DIM)
    times = torch.linspace(0, 1, n).expand(4, n)
    out = fusion(x, times)
    assert out.shape == (4, fusion.out_dim), (name, n, out.shape)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("name", FUSIONS.names())
def test_trains_end_to_end(name):
    torch.manual_seed(0)
    model = VideoClassifier(DIM, 5, TRAIN_FRAMES, name)
    x, times, y = torch.randn(6, TRAIN_FRAMES, DIM), torch.rand(6, TRAIN_FRAMES).sort(dim=1).values, torch.arange(6) % 5
    loss = torch.nn.functional.cross_entropy(model(x, times), y)
    loss.backward()
    assert all(p.grad is not None for p in model.head.parameters())
