"""统一的评估指标与结果记录。所有实验都通过这里出数字，保证可比。"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

RESULT_FIELDS = [
    "backbone", "method", "sampler", "num_frames", "seed",
    "top1", "mean_class_acc", "val_top1", "epochs", "lr", "train_seconds",
]


def confusion_matrix(labels: np.ndarray, preds: np.ndarray, num_classes: int) -> np.ndarray:
    """行是真实类别，列是预测类别。"""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (labels, preds), 1)
    return cm


def top1_accuracy(labels: np.ndarray, preds: np.ndarray) -> float:
    """Top-1 准确率（%），越高越好。"""
    return float((labels == preds).mean() * 100)


def mean_class_accuracy(labels: np.ndarray, preds: np.ndarray, num_classes: int) -> float:
    """各类别准确率的平均（%），越高越好。测试集类别均衡时与 top-1 相同。"""
    cm = confusion_matrix(labels, preds, num_classes)
    per_class = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    return float(per_class[cm.sum(axis=1) > 0].mean() * 100)


def append_result(path: str | Path, row: dict) -> None:
    """向结果表追加一行（自动写表头）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in RESULT_FIELDS})


def save_predictions(path: str | Path, video_ids: list[str], labels: np.ndarray, preds: np.ndarray, classes: list[str]) -> None:
    """保存逐视频预测，供混淆矩阵和失败案例分析使用。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video_id", "label", "pred", "label_name", "pred_name", "correct"])
        for vid, y, p in zip(video_ids, labels, preds):
            writer.writerow([vid, int(y), int(p), classes[y], classes[p], int(y == p)])
