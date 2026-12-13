"""Run from repo root after editable install. Select LR on training data only."""
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from actionrec.config import RunConfig
from actionrec.data.store import FeatureStore
from actionrec.engine.train import predict, train
from actionrec.eval.metrics import top1_accuracy
from actionrec.utils import pick_device

RATES = {
    "attention": [0.01, 0.03, 0.1],
    "difference": [0.01, 0.03, 0.1],
    "transformer": [0.0003, 0.001, 0.003],
}


def main():
    cfg = RunConfig(backbone="embeddinggemma2-740m", pool=16, num_frames=8, val_fraction=0.1)
    store = FeatureStore(Path(cfg.features_root) / cfg.backbone, cfg.manifest, "train", cfg.pool)
    device = pick_device()
    scores = {}
    for name, rates in RATES.items():
        scores[name] = {}
        for lr in rates:
            trial = replace(cfg, fusion=name, lr=lr)
            model, ids, seconds = train(trial, 0, store, device)
            pred, _ = predict(model, store, ids, trial, device)
            score = top1_accuracy(store.labels[ids].numpy(), pred)
            scores[name][lr] = score
            print(name, lr, score, seconds, flush=True)
    Path("results/fusion_control_validation.json").write_text(json.dumps(scores, indent=2) + "\n")
    for name, runs in scores.items():
        lr = max(runs, key=runs.get)
        subprocess.run([
            sys.executable, "-m", "actionrec.run", "configs/backbone_compare.toml",
            "--set", "experiment=fusion_controls", "--set", f"backbone={cfg.backbone}",
            "--set", "mode=train", "--set", "num_frames=8", "--set", f"fusion={name}",
            "--set", f"lr={lr}", "--set", "save_checkpoint=true",
        ], check=True)


if __name__ == "__main__":
    main()
