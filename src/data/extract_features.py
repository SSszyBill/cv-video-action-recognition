"""用冻结骨干提取每个视频的逐帧特征并缓存。

用法:
    python -m src.data.extract_features --manifest data/manifest_split1.csv --backbone clip-vit-b16

每个视频写一个文件 features/<backbone>/<class>/<video>.pt，内容为字典:
    features: float16 [T, D]   逐帧特征（未归一化）
    motion:   float32 [T]      每帧运动强度（供运动引导采样）
另外写 features/<backbone>/text_classes.pt，保存各类别的文本特征（零样本分类用）。
已存在的文件会跳过，中断后可以直接重跑。
"""

from __future__ import annotations

import argparse
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from tqdm import tqdm

from src.backbones import CLASS_PROMPT, IMAGE_SIZE, load_backbone, pick_device
from src.data.prepare import read_manifest
from src.data.video import decode_frames, motion_scores


def feature_path(features_dir: Path, video_id: str) -> Path:
    return features_dir / f"{video_id}.pt"


def save_atomic(obj, path: Path) -> None:
    """先写临时文件再改名，避免中断留下损坏的缓存。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest_split1.csv"))
    ap.add_argument("--backbone", default="clip-vit-b16")
    ap.add_argument("--out", type=Path, default=Path("features"))
    ap.add_argument("--stride", type=int, default=1, help="每隔多少帧取一帧（1 = 全部帧）")
    ap.add_argument("--max-frames", type=int, default=0, help="每个视频最多保留的帧数（0 = 不限）")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个视频（调试用）")
    ap.add_argument("--decode-workers", type=int, default=2, help="后台解码线程数")
    ap.add_argument("--decode-ahead", type=int, default=4, help="最多提前解码多少个视频")
    args = ap.parse_args(argv)

    rows = read_manifest(args.manifest)
    if args.limit > 0:
        rows = rows[: args.limit]
    features_dir = args.out / args.backbone
    device = pick_device(args.device)
    backbone = load_backbone(args.backbone, device)
    print(f"骨干 {args.backbone}（{backbone.dim} 维）, 设备 {device}, 共 {len(rows)} 个视频")

    failed: list[str] = []
    num_done = num_frames_total = 0
    todo = [r for r in rows if not feature_path(features_dir, r["video_id"]).exists()]
    print(f"已有缓存 {len(rows) - len(todo)} 个，待提取 {len(todo)} 个")

    def decode(row):
        return decode_frames(row["path"], size=IMAGE_SIZE, stride=args.stride, max_frames=args.max_frames)

    # 后台线程预先解码后面的视频，避免 GPU 等 ffmpeg；最多提前 decode_ahead 个，控制内存
    with ThreadPoolExecutor(args.decode_workers) as pool:
        pending = deque(pool.submit(decode, r) for r in todo[: args.decode_ahead])
        for k, row in enumerate(tqdm(todo, desc="提取特征")):
            fut = pending.popleft()
            if k + args.decode_ahead < len(todo):
                pending.append(pool.submit(decode, todo[k + args.decode_ahead]))
            try:
                frames = fut.result()
            except RuntimeError as e:
                failed.append(row["video_id"])
                tqdm.write(f"[跳过] {e}".splitlines()[0])
                continue
            out_path = feature_path(features_dir, row["video_id"])
            frames_t = torch.from_numpy(frames.copy())
            feats = torch.cat(
                [backbone.encode_image(frames_t[i : i + args.batch_size]) for i in range(0, len(frames_t), args.batch_size)]
            )
            save_atomic({"features": feats.half(), "motion": torch.from_numpy(motion_scores(frames))}, out_path)
            num_done += 1
            num_frames_total += len(frames)

    classes = sorted({r["class"] for r in read_manifest(args.manifest)})
    prompts = [CLASS_PROMPT.format(c.replace("_", " ")) for c in classes]
    save_atomic(
        {"classes": classes, "prompts": prompts, "embeddings": backbone.encode_text(prompts)},
        features_dir / "text_classes.pt",
    )

    print(f"本次新提取 {num_done} 个视频、{num_frames_total} 帧，缓存位于 {features_dir}")
    if failed:
        (features_dir / "failed.txt").write_text("\n".join(failed) + "\n")
        raise SystemExit(f"有 {len(failed)} 个视频解码失败，列表见 {features_dir / 'failed.txt'}")


if __name__ == "__main__":
    main()
