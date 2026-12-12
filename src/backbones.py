"""冻结的视觉骨干。只在特征提取阶段使用，训练阶段读缓存即可。

新增骨干（例如 EmbeddingGemma 2）：写一个带 `dim`、`encode_image`、`encode_text`
的类，并在 BACKBONES 里注册；特征提取、采样、训练代码都不用改。
"""

from __future__ import annotations

from typing import Callable

import torch

IMAGE_SIZE = 224
# 零样本分类用的提示词模板，{} 处填类别名（下划线替换为空格）
CLASS_PROMPT = "a video of a person doing {}"

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class ClipBackbone:
    def __init__(self, arch: str, pretrained: str, device: torch.device):
        import open_clip

        model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        # GPU/MPS 上用半精度：M4 上快约 25%，与 fp32 特征的余弦相似度 > 0.9999
        self.dtype = torch.float32 if device.type == "cpu" else torch.float16
        self.model = model.eval().to(device=device, dtype=self.dtype)
        self.tokenizer = open_clip.get_tokenizer(arch)
        self.device = device
        self.mean = torch.tensor(_CLIP_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(_CLIP_STD, device=device).view(1, 3, 1, 1)
        self.dim = int(self.model.encode_text(self.tokenizer(["x"]).to(device)).shape[-1])

    @torch.no_grad()
    def encode_image(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: uint8 [N, 224, 224, 3] -> float32 [N, dim]（未归一化，在 CPU 上）。"""
        x = frames.to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = ((x - self.mean) / self.std).to(self.dtype)
        return self.model.encode_image(x).float().cpu()

    @torch.no_grad()
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(texts).to(self.device)
        return self.model.encode_text(tokens).float().cpu()


BACKBONES: dict[str, Callable[[torch.device], object]] = {
    # OpenAI 原版权重训练时用的是 QuickGELU，必须用带 -quickgelu 后缀的配置，否则特征会偏
    "clip-vit-b16": lambda device: ClipBackbone("ViT-B-16-quickgelu", "openai", device),
}


def load_backbone(name: str, device: torch.device):
    if name not in BACKBONES:
        raise KeyError(f"未知骨干 {name!r}，可选: {sorted(BACKBONES)}")
    return BACKBONES[name](device)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
