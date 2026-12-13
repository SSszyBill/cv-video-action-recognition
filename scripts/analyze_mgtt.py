"""Audit checkpoints and perturb frame content while keeping time slots fixed."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from actionrec.data.store import FeatureStore
from actionrec.engine.records import ids_digest, load_records
from actionrec.models import VideoClassifier
from actionrec.utils import pick_device


def write_csv(name, rows):
    with Path(f"results/mgtt_{name}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def main():
    device = pick_device()
    store = FeatureStore("features/embeddinggemma2-740m", "data/manifest_split1.csv", "test", 16)
    n = len(store)
    b = store.batch(np.arange(n), "uniform", 8, False, np.random.default_rng(0))
    y = b.y.numpy()
    sit, stand = map(store.classes.index, ("sit", "stand"))
    rng = np.random.default_rng(2026)
    xs = [b.x, b.x.flip(1)]
    for _ in range(5):
        idx = rng.permuted(np.tile(np.arange(8), (n, 1)), axis=1)
        xs.append(b.x[torch.arange(n)[:, None], torch.from_numpy(idx)])
    records = []
    for exp in ("fusion_controls", "mgtt", "mgtt_matched", "mgtt_final"):
        records.extend(load_records(experiment=exp))
    rows, gates, final_gates = [], [], []
    classes = defaultdict(list)
    for r in records:
        c = r["config"]
        assert r["test_ids_sha1"] == ids_digest(store.video_ids)
        name = c["fusion_args"].get("variant", c["fusion"])
        if r["experiment"] == "mgtt_matched":
            name = "matched"
        path = Path("checkpoints") / r["experiment"] / (r["run_id"] + ".pt")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = VideoClassifier(store.dim, 51, 8, c["fusion"], c["fusion_args"])
        model.load_state_dict(ck["state_dict"])
        model.to(device).eval()
        times = b.times.to(device)
        preds = []
        for x in xs:
            x = x.to(device)
            logits = torch.cat([model(x[i : i + 128], times[i : i + 128]) for i in range(0, n, 128)])
            preds.append(logits.softmax(-1).argmax(-1).cpu().numpy())
        p, reverse, *shuffle = preds
        assert np.array_equal(p, r["predictions"]["pred"]), (name, r["seed"])
        classes[name].append([100 * np.mean(p[y == j] == j) for j in range(51)])
        row = dict(
            method=name,
            seed=r["seed"],
            lr=c["lr"],
            parameters=sum(t.numel() for t in model.parameters()),
            top1=r["metrics"]["top1"],
            sit=classes[name][-1][sit],
            stand=classes[name][-1][stand],
            mutual=int(np.sum(((p == sit) & (y == stand)) | ((p == stand) & (y == sit)))),
            reverse=100 * np.mean(reverse == y),
            shuffle=100 * np.mean(np.array(shuffle) == y),
            reverse_changed=100 * np.mean(reverse != p),
            shuffle_changed=100 * np.mean(np.array(shuffle) != p),
            seconds=r["train_seconds"],
        )
        rows.append(row)
        if name in ("adaptive", "global") or r["experiment"] == "mgtt_final":
            f = model.fusion
            x = b.x.to(device)
            _, g = f.residual(x, f.proj(x))
            if name == "global":
                print("global gate", r["seed"], g.item())
            else:
                for i, values in enumerate(g.squeeze(-1).cpu().tolist()):
                    target = gates if name == "adaptive" else final_gates
                    target.append(
                        dict(
                            seed=r["seed"],
                            video_id=store.video_ids[i],
                            label=store.classes[y[i]],
                            **{f"frame{j + 1}": v for j, v in enumerate(values)},
                        )
                    )
        print(name, r["seed"], row["top1"], flush=True)
    # The original mean run has predictions but no checkpoint for perturbation runs.
    for r in load_records(experiment="gemma_repro"):
        if r["identity"]["num_frames"] != 8:
            continue
        assert r["test_ids_sha1"] == ids_digest(store.video_ids)
        p = np.array(r["predictions"]["pred"])
        classes["mean"].append([100 * np.mean(p[y == j] == j) for j in range(51)])
        rows.append(
            dict(
                method="mean",
                seed=r["seed"],
                lr=r["config"]["lr"],
                parameters=(store.dim + 1) * 51,
                top1=r["metrics"]["top1"],
                sit=classes["mean"][-1][sit],
                stand=classes["mean"][-1][stand],
                mutual=int(np.sum(((p == sit) & (y == stand)) | ((p == stand) & (y == sit)))),
                seconds=r["train_seconds"],
            )
        )
    summary = []
    for name in classes:
        subset = [r for r in rows if r["method"] == name]
        assert sorted(r["seed"] for r in subset) == [0, 1, 2]
        avg = {k: round(np.mean([r[k] for r in subset]), 3) for k in subset[0] if k not in ("method", "seed")}
        avg["lr"] = subset[0]["lr"]
        summary.append(dict(method=name, std=round(np.std([r["top1"] for r in subset]), 3), **avg))
    write_csv("summary", summary)
    write_csv("seeds", rows)
    write_csv(
        "classes",
        [
            dict(label=label, **{k: np.mean(v, axis=0)[j] for k, v in classes.items()})
            for j, label in enumerate(store.classes)
        ],
    )
    if final_gates:
        write_csv("final_gates", final_gates)
    if gates:
        write_csv("gates", gates)


if __name__ == "__main__":
    main()
