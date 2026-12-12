"""用冻结骨干提取每个视频的帧特征并缓存（格式见 actionrec/data/cache.py）。

用法:
    python -m actionrec.data.extract --backbone clip-vit-b16                 # 全部帧
    python -m actionrec.data.extract --backbone embeddinggemma2-740m         # 默认每视频 16 帧
    python -m actionrec.data.extract --backbone clip-vit-b16 --frames uniform:16

已存在的视频会跳过，中断后可以直接重跑。若已有缓存的提取设置（meta.json）与本次不同，
直接报错，避免把不同设置的特征混在一起。
"""

from __future__ import annotations

import argparse
import datetime as dt
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from actionrec.backbones import BACKBONES, load_backbone
from actionrec.data import cache
from actionrec.data.hmdb51 import read_manifest
from actionrec.data.video import IMAGE_SIZE, decode_frames, motion_scores
from actionrec.sampling.samplers import uniform
from actionrec.utils import git_state

# 这些字段不同就视为另一套特征（created、git 等不参与比较）
_IDENTITY_KEYS = ("format_version", "backbone", "frames", "image_size", "preprocess", "backbone_meta")


def select_frames(num_total: int, frames: str) -> np.ndarray:
    kind, k = cache.parse_frames(frames)
    if kind == "all":
        return np.arange(num_total, dtype=np.int64)
    return uniform(num_total, k, False, None)


def check_meta(cache_dir: Path, meta: dict) -> None:
    try:
        old = cache.read_meta(cache_dir)
    except FileNotFoundError:
        sample = next((p for p in cache_dir.rglob("*.pt") if p.name != "text_classes.pt"), None)
        if sample is None:
            return
        raw = torch.load(sample, map_location="cpu")
        if "frame_idx" not in raw:
            # 第一版缓存：没有 meta.json，也没有 frame_idx，都是全部帧
            if meta["frames"] != "all":
                raise SystemExit(f"{cache_dir} 已有旧缓存（全部帧），不能用 frames={meta['frames']} 续写") from None
            return
        # 新格式但没有 meta.json：旧版本代码在提取中途被打断（那时 meta.json 最后才写）。
        # 用一个已有文件的帧数核对帧选择设置，对得上才续写。
        kind, k = cache.parse_frames(meta["frames"])
        n = len(raw["frame_idx"])
        if (kind == "all" and n != len(raw["motion"])) or (kind == "uniform" and n != k):
            raise SystemExit(f"{cache_dir} 已有的缓存每视频 {n} 帧，与 frames={meta['frames']} 不符") from None
        print(f"{cache_dir} 是上次中断的提取（没有 meta.json），按 frames={meta['frames']} 续写")
        return
    # 第一版缓存升级时 format_version 不同但内容兼容（读取时补 frame_idx）
    old = {**old, "format_version": old.get("format_version", cache.FORMAT_VERSION)}
    diff = {k: (old.get(k), meta.get(k)) for k in _IDENTITY_KEYS if old.get(k) != meta.get(k)}
    if diff:
        raise SystemExit(f"{cache_dir} 的已有缓存与本次提取设置不同: {diff}\n请换一个 --out 目录或删掉旧缓存")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", default="clip-vit-b16", choices=BACKBONES.names())
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest_split1.csv"))
    ap.add_argument("--out", type=Path, default=Path("features"), help="缓存根目录，实际写到 <out>/<骨干名>")
    ap.add_argument("--frames", default=None, help="缓存哪些帧: all 或 uniform:K（默认由骨干决定）")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个视频（调试用）")
    ap.add_argument("--decode-workers", type=int, default=2, help="后台解码线程数")
    ap.add_argument("--decode-ahead", type=int, default=4, help="最多提前解码多少个视频")
    args = ap.parse_args(argv)

    rows = read_manifest(args.manifest)
    if args.limit > 0:
        rows = rows[: args.limit]
    cache_dir = args.out / args.backbone
    backbone = load_backbone(args.backbone, args.device)
    frames = args.frames or backbone.default_frames
    cache.parse_frames(frames)
    meta = {
        "format_version": cache.FORMAT_VERSION,
        "backbone": args.backbone,
        "dim": backbone.dim,
        "frames": frames,
        "image_size": IMAGE_SIZE,
        "preprocess": "ffmpeg bicubic: 短边缩放到 224 后中心裁剪 224x224, RGB",
        "backbone_meta": backbone.meta(),
    }
    check_meta(cache_dir, meta)
    # 先写一份未完成标记的 meta.json，中途被打断也能正确续跑；完成后再写生成时间
    cache.write_meta(cache_dir, {**meta, "complete": False})
    print(f"骨干 {args.backbone}（{backbone.dim} 维），缓存帧 {frames}，共 {len(rows)} 个视频")

    todo = [r for r in rows if not cache.video_path(cache_dir, r["video_id"]).exists()]
    print(f"已有缓存 {len(rows) - len(todo)} 个，待提取 {len(todo)} 个")

    try:
        failed, num_done, num_encoded = _extract(args, rows, todo, cache_dir, frames, backbone)
        classes = sorted({r["class"] for r in read_manifest(args.manifest)})
        prompts = [backbone.text_prompt(c) for c in classes]
        cache.save_text(cache_dir, classes, prompts, backbone.encode_texts(prompts))
    finally:
        backbone.close()
    cache.write_meta(cache_dir, {**meta, "complete": True, "created": dt.datetime.now().isoformat(timespec="seconds"),
                                 "git": git_state()})

    print(f"本次新提取 {num_done} 个视频、编码 {num_encoded} 帧，缓存位于 {cache_dir}")
    if failed:
        (cache_dir / "failed.txt").write_text("\n".join(failed) + "\n")
        raise SystemExit(f"有 {len(failed)} 个视频解码失败，列表见 {cache_dir / 'failed.txt'}")


def _extract(args, rows, todo, cache_dir, frames, backbone) -> tuple[list[str], int, int]:
    failed: list[str] = []
    num_done = num_encoded = 0

    def decode(row):
        all_frames = decode_frames(row["path"])
        return all_frames, select_frames(len(all_frames), frames)

    # 后台线程预先解码后面的视频，避免骨干等 ffmpeg；最多提前 decode_ahead 个，控制内存
    with ThreadPoolExecutor(args.decode_workers) as pool:
        pending = deque(pool.submit(decode, r) for r in todo[: args.decode_ahead])
        for k, row in enumerate(tqdm(todo, desc="提取特征")):
            fut = pending.popleft()
            if k + args.decode_ahead < len(todo):
                pending.append(pool.submit(decode, todo[k + args.decode_ahead]))
            try:
                all_frames, idx = fut.result()
            except RuntimeError as e:
                failed.append(row["video_id"])
                tqdm.write(f"[跳过] {e}".splitlines()[0])
                continue
            # 短视频的 frame_idx 可能有重复，只编码不重复的帧
            uniq, inverse = np.unique(idx, return_inverse=True)
            chosen = all_frames[uniq]
            bs = backbone.batch_size
            feats = np.concatenate([backbone.encode_frames(chosen[i : i + bs]) for i in range(0, len(chosen), bs)])
            item = cache.VideoFeatures(torch.from_numpy(feats[inverse]), idx, motion_scores(all_frames))
            cache.save_video(cache_dir, row["video_id"], item)
            num_done += 1
            num_encoded += len(uniq)
    return failed, num_done, num_encoded


if __name__ == "__main__":
    main()
