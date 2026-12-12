"""在缓存的帧特征上训练分类模型（骨干冻结，只训练融合模块和分类头）。

用法:
    python -m src.train --sampler uniform --num-frames 8 --seeds 0 1 2

每个随机种子训练一次，测试集结果追加到 results/results.csv，
逐视频预测保存到 results/preds/。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.backbones import pick_device
from src.data.feature_store import FeatureStore
from src.eval.metrics import append_result, mean_class_accuracy, save_predictions, top1_accuracy
from src.models.fusion import FUSIONS, VideoClassifier
from src.sampling.samplers import SAMPLERS


def split_train_val(labels: torch.Tensor, val_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """从训练集里按类别分层留出验证集。划分固定，不随实验种子变化。"""
    all_ids = np.arange(len(labels))
    if val_fraction <= 0:
        return all_ids, np.array([], dtype=np.int64)
    rng = np.random.default_rng(0)
    val_ids = []
    for c in labels.unique().tolist():
        ids = all_ids[(labels == c).numpy()]
        val_ids.extend(rng.permutation(ids)[: max(1, round(len(ids) * val_fraction))])
    val_ids = np.sort(np.array(val_ids))
    return np.setdiff1d(all_ids, val_ids), val_ids


@torch.no_grad()
def predict(model, store: FeatureStore, ids, args, device) -> np.ndarray:
    """测试时采样是确定性的，每个视频只取一个视图。"""
    model.eval()
    rng = np.random.default_rng(0)
    preds = []
    for i in range(0, len(ids), args.batch_size):
        x, _ = store.batch(ids[i : i + args.batch_size], args.sampler, args.num_frames, train=False, rng=rng)
        preds.append(model(x.to(device)).argmax(dim=-1).cpu())
    return torch.cat(preds).numpy()


def run_seed(seed: int, train: FeatureStore, test: FeatureStore, args, device) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_ids, val_ids = split_train_val(train.labels, args.val_fraction)
    num_classes = len(train.classes)

    model = VideoClassifier(train.dim, num_classes, args.fusion).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    start = time.time()
    for _ in range(args.epochs):
        model.train()
        order = rng.permutation(train_ids)
        for i in range(0, len(order), args.batch_size):
            x, y = train.batch(order[i : i + args.batch_size], args.sampler, args.num_frames, train=True, rng=rng)
            loss = F.cross_entropy(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    train_seconds = time.time() - start

    test_ids = np.arange(len(test))
    preds = predict(model, test, test_ids, args, device)
    labels = test.labels.numpy()
    val_top1 = ""
    if len(val_ids):
        val_top1 = round(top1_accuracy(train.labels[val_ids].numpy(), predict(model, train, val_ids, args, device)), 2)

    run_name = f"{args.backbone}_{args.fusion}_{args.sampler}_f{args.num_frames}_seed{seed}"
    save_predictions(args.results_dir / "preds" / f"{run_name}.csv", test.video_ids, labels, preds, test.classes)
    row = {
        "backbone": args.backbone, "method": args.fusion, "sampler": args.sampler,
        "num_frames": args.num_frames, "seed": seed,
        "top1": round(top1_accuracy(labels, preds), 2),
        "mean_class_acc": round(mean_class_accuracy(labels, preds, num_classes), 2),
        "val_top1": val_top1, "epochs": args.epochs, "lr": args.lr,
        "train_seconds": round(train_seconds, 1),
    }
    append_result(args.results_dir / "results.csv", row)
    return row


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", default="clip-vit-b16")
    ap.add_argument("--features-root", type=Path, default=Path("features"))
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest_split1.csv"))
    ap.add_argument("--sampler", default="uniform", choices=sorted(SAMPLERS))
    ap.add_argument("--num-frames", type=int, default=8)
    ap.add_argument("--fusion", default="mean", choices=sorted(FUSIONS))
    # 默认值来自 uniform/8 帧/mean 在训练集留出 10% 验证集上的网格搜索
    # （lr 1e-3..1, epochs 30/60/100, wd 1e-4/1e-2），不看测试集
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-1)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--val-fraction", type=float, default=0.0, help="从训练集留出多少比例做验证（调超参时用，别拿测试集调）")
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    features_dir = args.features_root / args.backbone
    train = FeatureStore(features_dir, args.manifest, "train")
    test = FeatureStore(features_dir, args.manifest, "test")
    print(f"训练 {len(train)} 个视频, 测试 {len(test)} 个视频, {len(train.classes)} 类, 特征 {train.dim} 维, 设备 {device}")

    rows = [run_seed(seed, train, test, args, device) for seed in args.seeds]
    for r in rows:
        extra = f", val {r['val_top1']}" if r["val_top1"] != "" else ""
        print(f"  seed {r['seed']}: top-1 {r['top1']:.2f}{extra}")
    top1 = np.array([r["top1"] for r in rows])
    print(f"[{args.sampler}, {args.num_frames} 帧, {args.fusion}] top-1 = {top1.mean():.2f} ± {top1.std():.2f}（{len(rows)} 个种子）")


if __name__ == "__main__":
    main()
