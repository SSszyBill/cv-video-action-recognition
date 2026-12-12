"""通用注册表：骨干、采样器、融合方式都用它登记，按名字取用。

    FUSIONS = Registry("融合方式")

    @FUSIONS.register("mean")
    class MeanPool(...): ...

    FUSIONS.get("mean")      # 取出类；名字写错时报错并列出全部可选项
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any, Callable, Iterator


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, Any] = {}

    def register(self, name: str) -> Callable[[Any], Any]:
        def deco(obj):
            if name in self._items:
                raise KeyError(f"{self.kind} {name!r} 重复注册")
            self._items[name] = obj
            return obj

        return deco

    def get(self, name: str) -> Any:
        if name not in self._items:
            raise KeyError(f"未知{self.kind} {name!r}，可选: {self.names()}")
        return self._items[name]

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())

    def __len__(self) -> int:
        return len(self._items)


def import_submodules(package_name: str) -> None:
    """导入一个包下的全部模块，让模块里的 @register 生效。

    新增骨干或融合方式时只需在对应目录放一个文件，不用改任何 __init__.py，
    多人并行开发时不会在同一个文件上冲突。
    """
    package = importlib.import_module(package_name)
    for info in pkgutil.iter_modules(package.__path__):
        if not info.name.startswith("_"):
            importlib.import_module(f"{package_name}.{info.name}")
