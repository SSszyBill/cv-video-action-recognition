"""实验配置。一个 TOML 文件描述一组实验，报告里的每张表都对应 configs/ 下的一个文件。

    experiment = "sampling_ablation"     # 结果写到 results/runs/<experiment>/
    backbone = "clip-vit-b16"
    seeds = [0, 1, 2]

    [fusion_args]                        # 传给融合模块构造函数的关键字参数
    layers = 2

    [grid]                               # 每个键给一个列表，取笛卡尔积，展开成多组运行
    sampler = ["uniform", "tsn"]
    num_frames = [4, 8]
    "fusion_args.layers" = [1, 2]        # 带点的键可以扫嵌套参数

没写的字段用 RunConfig 的默认值。命令行 --set key=value 可以临时覆盖（值按 TOML 语法解析，
覆盖 grid 里的同名键时，该键不再展开）。
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

MODES = ("train", "zero_shot")


@dataclass
class RunConfig:
    experiment: str = "adhoc"
    mode: str = "train"  # train: 训练融合模块+分类头；zero_shot: 用类别文本特征直接分类
    backbone: str = "clip-vit-b16"
    pool: int = 0  # >0 时只在均匀取的 pool 帧里采样（跨骨干对比用）
    sampler: str = "uniform"
    num_frames: int = 8
    fusion: str = "mean"
    fusion_args: dict = field(default_factory=dict)
    # 默认值来自 uniform/8 帧/mean 在训练集留出 10% 验证集上的网格搜索（configs/tune_linear.toml）
    epochs: int = 30
    lr: float = 0.1
    weight_decay: float = 0.01
    batch_size: int = 128
    val_fraction: float = 0.0  # >0 时从训练集分层留出验证集（调超参用，别拿测试集调）
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    # 以下是运行环境，不影响结果，不参与运行标识
    features_root: str = "features"
    manifest: str = "data/manifest_split1.csv"
    results_dir: str = "results"
    checkpoints_dir: str = "checkpoints"
    device: str = "auto"
    save_checkpoint: bool = False

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode 必须是 {MODES} 之一，而不是 {self.mode!r}")
        if self.num_frames < 1 or self.pool < 0:
            raise ValueError("num_frames 必须 >= 1，pool 必须 >= 0")
        if self.pool and self.num_frames > self.pool:
            raise ValueError(f"num_frames={self.num_frames} 大于 pool={self.pool}")
        if self.mode == "zero_shot":
            self.seeds = self.seeds[:1]  # 零样本没有随机性

    def identity(self) -> dict:
        """决定实验结果的字段（不含种子）。相同 identity 的运行是同一配置的不同种子。"""
        d = asdict(self)
        for k in RUNTIME_KEYS | {"seeds", "experiment"}:
            d.pop(k)
        if self.mode == "zero_shot":
            for k in TRAIN_KEYS:
                d.pop(k)
        return d

    def run_id(self, seed: int) -> str:
        """可读的名字 + 配置哈希。同一配置同一种子重跑会覆盖同一条记录。"""
        ident = self.identity()
        digest = hashlib.sha1(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:8]
        method = "zeroshot" if self.mode == "zero_shot" else self.fusion
        pool = f"_pool{self.pool}" if self.pool else ""
        return f"{self.backbone}_{method}_{self.sampler}_f{self.num_frames}{pool}_s{seed}_{digest}"


RUNTIME_KEYS = {"features_root", "manifest", "results_dir", "checkpoints_dir", "device", "save_checkpoint"}
TRAIN_KEYS = {"fusion", "fusion_args", "epochs", "lr", "weight_decay", "batch_size", "val_fraction"}
FIELD_NAMES = {f.name for f in fields(RunConfig)}


def _parse_value(text: str):
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text  # 不是合法 TOML 值就当字符串，例如 --set sampler=tsn


def _set_dotted(d: dict, key: str, value) -> None:
    parts = key.split(".")
    if parts[0] not in FIELD_NAMES:
        raise KeyError(f"未知配置项 {parts[0]!r}，可选: {sorted(FIELD_NAMES)}")
    if len(parts) > 2 or (len(parts) == 2 and parts[0] != "fusion_args"):
        raise KeyError(f"只有 fusion_args 支持嵌套键，{key!r} 不合法")
    if len(parts) == 2:
        d.setdefault("fusion_args", {})[parts[1]] = value
    else:
        d[key] = value


def load_experiment(path: str | Path | None = None, overrides: list[str] | None = None) -> list[RunConfig]:
    data: dict = {}
    if path is not None:
        with open(path, "rb") as f:
            data = tomllib.load(f)
        data.setdefault("experiment", Path(path).stem)
    grid: dict = data.pop("grid", {})

    base: dict = {}
    for key, value in data.items():
        _set_dotted(base, key, value)
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--set 需要 key=value 形式，而不是 {item!r}")
        grid.pop(key.strip(), None)
        _set_dotted(base, key.strip(), _parse_value(value.strip()))

    for key, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"grid.{key} 必须是非空列表")
    keys = list(grid)
    configs = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        d = copy.deepcopy(base)
        for k, v in zip(keys, combo):
            _set_dotted(d, k, v)
        configs.append(RunConfig(**d))
    return configs
