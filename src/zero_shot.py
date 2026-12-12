"""零样本 baseline：不训练，直接用类别文本特征和视频特征的余弦相似度分类。

用法:
    python -m src.zero_shot --sampler uniform --num-frames 8

要求骨干的图像特征和文本特征在同一空间（CLIP 满足）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data.feature_store import FeatureStore
from src.eval.metrics import append_result, mean_class_accuracy, save_predictions, top1_accuracy
from src.sampling.samplers import SAMPLERS


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", default="clip-vit-b16")
    ap.add_argument("--features-root", type=Path, default=Path("features"))
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest_split1.csv"))
    ap.add_argument("--sampler", default="uniform", choices=sorted(SAMPLERS))
    ap.add_argument("--num-frames", type=int, default=8)
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args(argv)

    features_dir = args.features_root / args.backbone
    test = FeatureStore(features_dir, args.manifest, "test")
    text = torch.load(features_dir / "text_classes.pt", map_location="cpu")
    if text["classes"] != test.classes:
        raise ValueError("文本特征的类别顺序与 manifest 不一致，请重新运行特征提取")
    text_emb = F.normalize(text["embeddings"].float(), dim=-1)

    rng = np.random.default_rng(0)
    preds = []
    for i in range(0, len(test), 256):
        x, _ = test.batch(range(i, min(i + 256, len(test))), args.sampler, args.num_frames, train=False, rng=rng)
        video_emb = F.normalize(x.mean(dim=1), dim=-1)
        preds.append((video_emb @ text_emb.T).argmax(dim=-1))
    preds = torch.cat(preds).numpy()
    labels = test.labels.numpy()

    top1 = top1_accuracy(labels, preds)
    run_name = f"{args.backbone}_zero-shot_{args.sampler}_f{args.num_frames}"
    save_predictions(args.results_dir / "preds" / f"{run_name}.csv", test.video_ids, labels, preds, test.classes)
    append_result(
        args.results_dir / "results.csv",
        {
            "backbone": args.backbone, "method": "zero-shot", "sampler": args.sampler,
            "num_frames": args.num_frames, "top1": round(top1, 2),
            "mean_class_acc": round(mean_class_accuracy(labels, preds, len(test.classes)), 2),
        },
    )
    print(f"[零样本, {args.sampler}, {args.num_frames} 帧] top-1 = {top1:.2f}")


if __name__ == "__main__":
    main()
