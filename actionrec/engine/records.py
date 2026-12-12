"""运行记录：每次运行（一个配置的一个种子）写一个 JSON，这是"训练"和"分析"之间的接口。

    results/runs/<experiment>/<run_id>.json

每人只新增自己的文件，git 合并不会冲突；同一配置同一种子重跑会覆盖同一个文件。
记录内容：
    experiment, run_id, seed, config（完整配置）, identity（决定结果的字段）
    metrics: top1, mean_class_acc, val_top1（没有验证集时为 null）
    predictions: pred, confidence  按 manifest 中测试集的顺序，与 test_ids_sha1 对应
    feature_meta（特征缓存的 meta.json 摘要）, git, created, train_seconds
用 load_predictions() 把预测还原成逐视频的表（C 做混淆矩阵、错例分析用）。
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from actionrec.config import RunConfig
from actionrec.data.hmdb51 import read_manifest
from actionrec.utils import git_state, write_text_atomic


def ids_digest(video_ids: list[str]) -> str:
    return hashlib.sha1("\n".join(video_ids).encode()).hexdigest()


def record_path(cfg: RunConfig, seed: int) -> Path:
    return Path(cfg.results_dir) / "runs" / cfg.experiment / f"{cfg.run_id(seed)}.json"


def write_record(cfg: RunConfig, seed: int, *, metrics: dict, preds: np.ndarray, confidence: np.ndarray,
                 test_ids: list[str], feature_meta: dict, train_seconds: float | None = None) -> Path:
    record = {
        "experiment": cfg.experiment,
        "run_id": cfg.run_id(seed),
        "seed": seed,
        "identity": cfg.identity(),
        "config": asdict(cfg),
        "metrics": metrics,
        "train_seconds": None if train_seconds is None else round(train_seconds, 1),
        "feature_meta": {k: feature_meta.get(k) for k in ("backbone", "frames", "dim", "backbone_meta")},
        "git": git_state(),
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "test_ids_sha1": ids_digest(test_ids),
        "predictions": {
            "pred": [int(p) for p in preds],
            "confidence": [round(float(c), 4) for c in confidence],
        },
    }
    path = record_path(cfg, seed)
    write_text_atomic(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n", path)
    return path


def load_records(results_dir: str | Path = "results", experiment: str | None = None) -> list[dict]:
    root = Path(results_dir) / "runs"
    pattern = f"{experiment}/*.json" if experiment else "*/*.json"
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob(pattern))]


def load_predictions(record: dict, manifest: str | Path = "data/manifest_split1.csv") -> list[dict]:
    """逐视频预测：video_id, label, pred, label_name, pred_name, correct, confidence。"""
    rows = read_manifest(manifest)
    classes = sorted({r["class"] for r in rows})
    test = [r for r in rows if r["subset"] == "test"]
    if ids_digest([r["video_id"] for r in test]) != record["test_ids_sha1"]:
        raise ValueError("manifest 的测试集与该运行记录不一致")
    out = []
    for r, p, c in zip(test, record["predictions"]["pred"], record["predictions"]["confidence"]):
        out.append({
            "video_id": r["video_id"], "label": r["label"], "pred": p,
            "label_name": r["class"], "pred_name": classes[p], "correct": int(r["label"] == p), "confidence": c,
        })
    return out
