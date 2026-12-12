"""汇总 results/results.csv：按配置合并多个随机种子，输出均值 ± 标准差。

用法:
    python -m src.eval.summarize                    # 打印全部配置
    python -m src.eval.summarize --out results/summary.md

输出两张表:
  1. 全部配置的明细（每行一个 骨干/方法/采样/帧数 组合）
  2. 采样消融矩阵：行是采样策略，列是帧数，单元格是 top-1 均值 ± 标准差
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def group(rows: list[dict]) -> dict[tuple, dict]:
    """同一配置的多次运行合并；同一配置同一种子跑了多次时只取最后一次。"""
    latest: dict[tuple, dict] = {}
    for r in rows:
        key = (r["backbone"], r["method"], r["sampler"], int(r["num_frames"]), r["seed"])
        latest[key] = r
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for (bb, method, sampler, n, _), r in latest.items():
        groups[(bb, method, sampler, n)].append(r)
    out = {}
    for key, rs in groups.items():
        top1 = np.array([float(r["top1"]) for r in rs])
        out[key] = {"mean": top1.mean(), "std": top1.std(), "n": len(rs)}
    return out


def fmt(stat: dict) -> str:
    if stat["n"] == 1:
        return f"{stat['mean']:.2f}"
    return f"{stat['mean']:.2f} ± {stat['std']:.2f}"


def detail_table(stats: dict) -> str:
    lines = ["| 骨干 | 方法 | 采样 | 帧数 | top-1 (%) | 种子数 |", "|---|---|---|---|---|---|"]
    for (bb, method, sampler, n), s in sorted(stats.items()):
        lines.append(f"| {bb} | {method} | {sampler} | {n} | {fmt(s)} | {s['n']} |")
    return "\n".join(lines)


def ablation_table(stats: dict, backbone: str, method: str) -> str:
    cells = {(sampler, n): s for (bb, m, sampler, n), s in stats.items() if bb == backbone and m == method}
    if not cells:
        return ""
    samplers = sorted({k[0] for k in cells})
    frames = sorted({k[1] for k in cells})
    # 每一列（同一帧数）里最好的采样策略加粗
    best = {n: max((cells[(s, n)]["mean"], s) for s in samplers if (s, n) in cells)[1] for n in frames}
    lines = [
        f"**采样消融**（{backbone}, {method}）",
        "",
        "| 采样 \\ 帧数 | " + " | ".join(str(n) for n in frames) + " |",
        "|---" * (len(frames) + 1) + "|",
    ]
    for s in samplers:
        row = []
        for n in frames:
            if (s, n) not in cells:
                row.append("—")
            elif best[n] == s:
                row.append(f"**{fmt(cells[(s, n)])}**")
            else:
                row.append(fmt(cells[(s, n)]))
        lines.append(f"| {s} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results/results.csv"))
    ap.add_argument("--out", type=Path, default=None, help="同时写入 Markdown 文件")
    args = ap.parse_args(argv)

    stats = group(load(args.results))
    parts = [detail_table(stats)]
    for bb, method in sorted({(k[0], k[1]) for k in stats if k[1] != "zero-shot"}):
        table = ablation_table(stats, bb, method)
        if table:
            parts.append(table)
    text = "\n\n".join(parts) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
