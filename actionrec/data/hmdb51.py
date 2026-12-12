"""根据 HMDB51 官方划分文件生成 manifest（全组唯一的数据划分来源）。

用法:
    python -m actionrec.data.hmdb51 --data-root data/hmdb51 --splits-dir data/splits --split 1

划分文件形如 `brush_hair_test_split1.txt`，每行 `<视频名>.avi <标记>`：
标记 1 = 训练，2 = 测试，0 = 该划分不使用。
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

MANIFEST_FIELDS = ["video_id", "class", "label", "subset", "path"]
SUBSET_BY_FLAG = {"1": "train", "2": "test"}
# 官方 split 的标准规模：每类 70 个训练、30 个测试
EXPECTED_COUNTS = {"train": 3570, "test": 1530}


def read_split(splits_dir: Path, split: int) -> tuple[list[str], list[tuple[str, str, str]]]:
    """返回 (按字母序的类别列表, [(类别, 视频文件名, 子集)])。"""
    suffix = f"_test_split{split}.txt"
    files = sorted(splits_dir.rglob(f"*{suffix}"))
    if not files:
        raise FileNotFoundError(f"在 {splits_dir} 下没有找到 *{suffix}")

    entries: list[tuple[str, str, str]] = []
    for f in files:
        cls = f.name[: -len(suffix)]
        for line in f.read_text().splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue
            name, flag = parts
            subset = SUBSET_BY_FLAG.get(flag)
            if subset is not None:
                entries.append((cls, name, subset))
    classes = sorted({cls for cls, _, _ in entries})
    return classes, entries


def index_videos(data_root: Path) -> tuple[dict[tuple[str, str], Path], dict[str, list[Path]]]:
    """按 (所在目录名, 文件名) 和 文件名 两种方式索引所有 .avi，兼容不同镜像的目录结构。"""
    by_dir_and_name: dict[tuple[str, str], Path] = {}
    by_name: dict[str, list[Path]] = defaultdict(list)
    for p in data_root.rglob("*.avi"):
        if p.name.startswith("._"):  # macOS 解压产生的资源文件
            continue
        by_dir_and_name[(p.parent.name, p.name)] = p
        by_name[p.name].append(p)
    return by_dir_and_name, by_name


def build_manifest(data_root: Path, splits_dir: Path, split: int) -> tuple[list[dict], list[str]]:
    classes, entries = read_split(splits_dir, split)
    label_of = {cls: i for i, cls in enumerate(classes)}
    by_dir_and_name, by_name = index_videos(data_root)

    rows: list[dict] = []
    missing: list[str] = []
    for cls, name, subset in entries:
        path = by_dir_and_name.get((cls, name))
        if path is None and len(by_name.get(name, [])) == 1:
            path = by_name[name][0]
        if path is None:
            missing.append(f"{cls}/{name}")
            continue
        rows.append(
            {
                "video_id": f"{cls}/{Path(name).stem}",
                "class": cls,
                "label": label_of[cls],
                "subset": subset,
                "path": str(path),
            }
        )
    rows.sort(key=lambda r: (r["subset"], r["video_id"]))
    return rows, missing


def read_manifest(path: str | Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=Path("data/hmdb51"))
    ap.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    ap.add_argument("--split", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--out", type=Path, default=None, help="默认 data/manifest_split<N>.csv")
    ap.add_argument("--allow-missing", action="store_true", help="有视频找不到时仍然写出 manifest")
    args = ap.parse_args(argv)

    rows, missing = build_manifest(args.data_root, args.splits_dir, args.split)
    if missing:
        print(f"[警告] 划分文件里有 {len(missing)} 个视频在 {args.data_root} 下找不到，例如: {missing[:5]}")
        if not args.allow_missing:
            raise SystemExit("数据不完整，已中止。确认解压完整后重试，或加 --allow-missing。")

    out = args.out or Path(f"data/manifest_split{args.split}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(r["subset"] for r in rows)
    num_classes = len({r["class"] for r in rows})
    print(f"已写入 {out}: {num_classes} 类, 训练 {counts['train']} 个, 测试 {counts['test']} 个")
    if dict(counts) != EXPECTED_COUNTS or num_classes != 51:
        print("[警告] 与官方规模不一致（应为 51 类, 训练 3570, 测试 1530），请检查数据。")


if __name__ == "__main__":
    main()
