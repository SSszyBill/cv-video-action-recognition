"""From the repository root: python scripts/run_mgtt.py."""

import json
from dataclasses import replace
from pathlib import Path

from actionrec.config import RunConfig
from actionrec.data.store import FeatureStore
from actionrec.engine.train import predict, train
from actionrec.eval.metrics import top1_accuracy
from actionrec.run import Stores, run_one
from actionrec.utils import pick_device

VARIANTS = ("direct", "global", "adaptive", "appearance", "no_position")


def run(variants=VARIANTS, experiment="mgtt", select_one=False):
    device = pick_device()
    cfg = RunConfig(
        experiment=experiment,
        backbone="embeddinggemma2-740m",
        pool=16,
        num_frames=8,
        fusion="mgtt",
        save_checkpoint=True,
    )
    store = FeatureStore(Path(cfg.features_root) / cfg.backbone, cfg.manifest, "train", cfg.pool)
    chosen = []
    validation = {}
    for variant in variants:
        base = replace(cfg, fusion_args={"variant": variant})
        scores = {}
        for lr in (0.0003, 0.001, 0.003):
            trial = replace(base, lr=lr, val_fraction=0.1)
            model, ids, seconds = train(trial, 0, store, device)
            pred, _ = predict(model, store, ids, trial, device)
            scores[lr] = top1_accuracy(store.labels[ids].numpy(), pred)
            print("val", variant, lr, scores[lr], seconds, flush=True)
        best = max(scores, key=scores.get)
        chosen.append(replace(base, lr=best))
        validation[variant] = dict(scores=scores, selected=best, n=len(ids))
    Path(f"results/{experiment}_validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    if select_one:
        chosen = [max(chosen, key=lambda c: validation[c.fusion_args["variant"]]["scores"][c.lr])]
    else:
        chosen.append(replace(cfg, experiment="mgtt_matched", fusion="transformer", lr=0.0003))
    stores = Stores()
    for config in chosen:
        for seed in config.seeds:
            print("test", config.fusion_args, seed, run_one(config, seed, stores, device), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    if parser.parse_args().final:
        run(("norm", "mlp", "norm_mlp"), "mgtt_final", True)
    else:
        run()
