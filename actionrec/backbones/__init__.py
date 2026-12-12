"""冻结的视觉骨干。只在特征提取阶段使用，训练阶段只读缓存。

新增骨干：在本目录放一个模块，写一个 Backbone 子类，用 @BACKBONES.register("名字")
登记一个工厂函数 `factory(device: str) -> Backbone`。不用改别的文件。
"""

from actionrec.backbones.base import BACKBONES, Backbone, load_backbone
from actionrec.registry import import_submodules

import_submodules(__name__)

__all__ = ["BACKBONES", "Backbone", "load_backbone"]
