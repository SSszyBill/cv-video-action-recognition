"""时序融合模块的接口与注册表。

融合模块把一段视频的 n 个帧特征合成一个视频特征：

    class MyFusion(Fusion):
        def __init__(self, dim, num_frames, *, layers=2, dropout=0.1):   # 超参全部用关键字参数
            super().__init__(dim, num_frames)
            ...
            self.out_dim = ...            # 输出维度，默认等于 dim

        def forward(self, x, times):      # x: [B, n, D]，times: [B, n]（0~1 的相对时间）
            return ...                    # [B, out_dim]

在 actionrec/models/fusions/ 下新建一个文件，用 @FUSIONS.register("名字") 登记即可，
实验配置里写 fusion = "名字"，超参放在 [fusion_args] 表里。tests/test_fusion_contract.py
会自动检查所有登记过的融合模块。

注意：测试时 n 可能与训练时不同（帧数消融），融合模块要能处理任意 n >= 1。
"""

from __future__ import annotations

import torch
from torch import nn

from actionrec.registry import Registry

FUSIONS = Registry("融合方式")


class Fusion(nn.Module):
    def __init__(self, dim: int, num_frames: int):
        super().__init__()
        self.dim = dim
        self.num_frames = num_frames
        self.out_dim = dim

    def forward(self, x: torch.Tensor, times: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError
