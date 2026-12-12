"""骨干接口。所有骨干都实现这几个成员，提取脚本只依赖这里。"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from actionrec.registry import Registry

BACKBONES = Registry("骨干")

# 零样本分类的类别描述，{} 处填类别名（下划线替换为空格）。
# 各骨干可以在 text_prompt() 里再套一层自己的提示格式。
CLASS_PROMPT = "a video of a person doing {}"


class Backbone(ABC):
    """冻结的图文编码器。

    图像特征与文本特征在同一空间时（CLIP、EmbeddingGemma 2 都是），才能做零样本分类。
    """

    #: 注册名，由 load_backbone 填写
    name: str = ""
    #: 特征维度
    dim: int
    #: 一次编码多少帧
    batch_size: int = 64
    #: 不指定 --frames 时默认缓存哪些帧："all" 或 "uniform:K"
    default_frames: str = "all"

    @abstractmethod
    def encode_frames(self, frames: np.ndarray) -> np.ndarray:
        """uint8 [N, H, W, 3] RGB -> float32 [N, dim]（不需要归一化）。"""

    @abstractmethod
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """文本 -> float32 [N, dim]。"""

    def text_prompt(self, class_name: str) -> str:
        return CLASS_PROMPT.format(class_name.replace("_", " "))

    def meta(self) -> dict:
        """写进特征缓存 meta.json 的信息：权重版本、精度、预处理等。

        两次提取的 meta 不同（换了权重或精度），提取脚本会拒绝把它们混进同一个缓存。
        """
        return {}

    def close(self) -> None:  # noqa: B027  可选的钩子，默认什么都不做
        pass


def load_backbone(name: str, device: str = "auto") -> Backbone:
    backbone = BACKBONES.get(name)(device)
    backbone.name = name
    return backbone
