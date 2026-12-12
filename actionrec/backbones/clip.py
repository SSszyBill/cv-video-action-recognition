"""OpenAI CLIP（open_clip 实现）。"""

from __future__ import annotations

import numpy as np
import torch

from actionrec.backbones.base import BACKBONES, Backbone
from actionrec.utils import pick_device

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class ClipBackbone(Backbone):
    batch_size = 64
    default_frames = "all"

    def __init__(self, arch: str, pretrained: str, device: str = "auto"):
        import open_clip

        self.arch, self.pretrained = arch, pretrained
        self.device = pick_device(device)
        model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        # GPU/MPS 上用半精度：M4 上快约 25%，与 fp32 特征的余弦相似度 > 0.9999
        self.dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        self.model = model.eval().to(device=self.device, dtype=self.dtype)
        self.tokenizer = open_clip.get_tokenizer(arch)
        self.mean = torch.tensor(_CLIP_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(_CLIP_STD, device=self.device).view(1, 3, 1, 1)
        self.dim = int(self.encode_texts(["x"]).shape[-1])

    @torch.no_grad()
    def encode_frames(self, frames: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = ((x - self.mean) / self.std).to(self.dtype)
        return self.model.encode_image(x).float().cpu().numpy()

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer(texts).to(self.device)
        return self.model.encode_text(tokens).float().cpu().numpy()

    def meta(self) -> dict:
        # 精度随设备变化（GPU 半精度、CPU 单精度），特征几乎一致，不计入
        return {"library": "open_clip", "arch": self.arch, "pretrained": self.pretrained}


# OpenAI 原版权重训练时用的是 QuickGELU，必须用带 -quickgelu 后缀的配置，否则特征会偏
@BACKBONES.register("clip-vit-b16")
def clip_vit_b16(device: str = "auto") -> ClipBackbone:
    return ClipBackbone("ViT-B-16-quickgelu", "openai", device)
