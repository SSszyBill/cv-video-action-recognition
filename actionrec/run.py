"""运行一组实验（全组唯一的训练/评估入口）。

用法:
    python -m actionrec.run configs/baseline.toml
    python -m actionrec.run configs/sampling_ablation.toml --resume       # 跳过已有记录，断点续跑
    python -m actionrec.run configs/baseline.toml --set sampler=tsn --set num_frames=4
    python -m actionrec.run configs/sampling_ablation.toml --dry-run      # 只列出要跑的配置

每个种子写一条记录到 results/runs/<experiment>/，之后用 python -m actionrec.eval.summarize 汇总。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from actionrec.config import RunConfig, load_experiment
from actionrec.data.cache import load_text
from actionrec.data.store import FeatureStore
from actionrec.engine.records import record_path, write_record
from actionrec.engine.train import predict, train
from actionrec.engine.zero_shot import predict_zero_shot
from actionrec.eval.metrics import compute_metrics, top1_accuracy
from actionrec.models import FUSIONS
from actionrec.sampling.samplers import SAMPLERS
from actionrec.utils import pick_device


def validate(cfg: RunConfig) -> None:
    SAMPLERS.get(cfg.sampler)
    if cfg.mode == "train":
        FUSIONS.get(cfg.fusion)


def store_key(cfg: RunConfig) -> tuple:
    return (cfg.features_root, cfg.backbone, cfg.manifest, cfg.pool)


class Stores:
    """按 (骨干, pool) 缓存读进来的特征；配置按这个键排好序，同一时间只占一份内存。"""

    def __init__(self):
        self.key = None
        self.train = self.test = None

    def get(self, cfg: RunConfig) -> tuple[FeatureStore, FeatureStore]:
        key = store_key(cfg)
        if key != self.key:
            self.train = self.test = None
            cache_dir = Path(cfg.features_root) / cfg.backbone
            print(f"读取特征 {cache_dir}" + (f"（pool={cfg.pool}）" if cfg.pool else ""))
            self.train = FeatureStore(cache_dir, cfg.manifest, "train", cfg.pool)
            self.test = FeatureStore(cache_dir, cfg.manifest, "test", cfg.pool)
            self.key = key
        return self.train, self.test


def run_one(cfg: RunConfig, seed: int, stores: Stores, device) -> dict:
    train_store, test_store = stores.get(cfg)
    labels = test_store.labels.numpy()
    num_classes = len(test_store.classes)
    seconds = None
    if cfg.mode == "zero_shot":
        preds, conf = predict_zero_shot(cfg, test_store, load_text(Path(cfg.features_root) / cfg.backbone))
        metrics = {**compute_metrics(labels, preds, num_classes), "val_top1": None}
    else:
        model, val_ids, seconds = train(cfg, seed, train_store, device)
        preds, conf = predict(model, test_store, np.arange(len(test_store)), cfg, device)
        val_top1 = None
        if len(val_ids):
            val_pred, _ = predict(model, train_store, val_ids, cfg, device)
            val_top1 = round(top1_accuracy(train_store.labels[val_ids].numpy(), val_pred), 2)
        metrics = {**compute_metrics(labels, preds, num_classes), "val_top1": val_top1}
        if cfg.save_checkpoint:
            path = Path(cfg.checkpoints_dir) / cfg.experiment / f"{cfg.run_id(seed)}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": asdict(cfg), "seed": seed, "state_dict": model.state_dict()}, path)
    write_record(cfg, seed, metrics=metrics, preds=preds, confidence=conf, test_ids=test_store.video_ids,
                 feature_meta=train_store.meta, train_seconds=seconds)
    return metrics


def describe(cfg: RunConfig) -> str:
    if cfg.mode == "zero_shot":
        method = "零样本"
    else:
        args = ",".join(f"{k}={v}" for k, v in sorted(cfg.fusion_args.items()))
        method = cfg.fusion + (f"({args})" if args else "")
        # 训练超参与默认值不同时也写出来，否则超参搜索的各组在输出里分不开
        default = RunConfig()
        changed = [f"{k}={getattr(cfg, k)}" for k in ("lr", "epochs", "weight_decay", "batch_size", "val_fraction")
                   if getattr(cfg, k) != getattr(default, k)]
        method += f" {' '.join(changed)}" if changed else ""
    pool = f", pool {cfg.pool}" if cfg.pool else ""
    return f"[{cfg.backbone}, {method}, {cfg.sampler}, {cfg.num_frames} 帧{pool}]"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path, nargs="?", help="实验配置 TOML（不给则全用默认值）")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--resume", action="store_true", help="跳过已有运行记录的配置和种子")
    ap.add_argument("--dry-run", action="store_true", help="只列出将要运行的配置")
    args = ap.parse_args(argv)

    configs = load_experiment(args.config, args.overrides)
    for cfg in configs:
        validate(cfg)
    configs.sort(key=store_key)
    jobs = [(c, s) for c in configs for s in c.seeds if not (args.resume and record_path(c, s).exists())]
    print(f"实验 {configs[0].experiment}: {len(configs)} 组配置，{len(jobs)} 次运行")
    if args.dry_run:
        for cfg, seed in jobs:
            print(f"  {describe(cfg)} seed {seed} -> {record_path(cfg, seed)}")
        return

    device = pick_device(configs[0].device)
    stores = Stores()
    results: dict[str, list[float]] = {}
    for k, (cfg, seed) in enumerate(jobs, 1):
        m = run_one(cfg, seed, stores, device)
        val = f", val {m['val_top1']:.2f}" if m["val_top1"] is not None else ""
        print(f"  ({k}/{len(jobs)}) {describe(cfg)} seed {seed}: top-1 {m['top1']:.2f}{val}")
        results.setdefault(describe(cfg), []).append(m["top1"])
    for name, top1 in results.items():
        print(f"{name} top-1 = {np.mean(top1):.2f} ± {np.std(top1):.2f}（{len(top1)} 个种子）")


if __name__ == "__main__":
    main()
