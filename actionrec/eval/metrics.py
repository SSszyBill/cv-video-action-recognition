"""统一的评估指标。所有实验都通过这里出数字，保证可比。"""

from __future__ import annotations

import numpy as np


def confusion_matrix(labels: np.ndarray, preds: np.ndarray, num_classes: int) -> np.ndarray:
    """行是真实类别，列是预测类别。"""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(labels), np.asarray(preds)), 1)
    return cm


def top1_accuracy(labels: np.ndarray, preds: np.ndarray) -> float:
    """Top-1 准确率（%），越高越好。"""
    return float((np.asarray(labels) == np.asarray(preds)).mean() * 100)


def mean_class_accuracy(labels: np.ndarray, preds: np.ndarray, num_classes: int) -> float:
    """各类别准确率的平均（%），越高越好。测试集类别均衡时与 top-1 相同。"""
    cm = confusion_matrix(labels, preds, num_classes)
    per_class = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    return float(per_class[cm.sum(axis=1) > 0].mean() * 100)


def compute_metrics(labels: np.ndarray, preds: np.ndarray, num_classes: int) -> dict:
    return {
        "top1": round(top1_accuracy(labels, preds), 2),
        "mean_class_acc": round(mean_class_accuracy(labels, preds, num_classes), 2),
    }
