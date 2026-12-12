"""汇总运行记录：同一配置的多个种子合并成 均值 ± 标准差。

用法:
    python -m actionrec.eval.summarize                          # 打印全部实验
    python -m actionrec.eval.summarize --experiment sampling_ablation
    python -m actionrec.eval.summarize --out results/summary.md

每个实验输出:
  1. 明细表：只列出该实验里取值不同的配置项
  2. 若帧数和另一项（采样/骨干/方法/pool）都在变化，再输出一张 行=该项、列=帧数 的矩阵，
     每列最好的结果加粗
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from actionrec.engine.records import load_records

PIVOT_ROWS = ("sampler", "backbone", "method", "pool")


def flatten(identity: dict) -> dict:
    out = {}
    for k, v in identity.items():
        if isinstance(v, dict):
            out.update({f"{k}.{kk}": vv for kk, vv in v.items()})
        else:
            out[k] = v
    # 方法 = 融合方式，零样本记为 zero-shot；mode/fusion 不再单独列出
    out["method"] = "zero-shot" if out.pop("mode") == "zero_shot" else out.get("fusion")
    out.pop("fusion", None)
    return out


def aggregate(records: list[dict]) -> dict[str, list[dict]]:
    """返回 {实验名: [每个配置一条: {config: 扁平配置, top1, mean_class_acc, val_top1: (mean, std) , n}]}。"""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["experiment"], json.dumps(r["identity"], sort_keys=True))].append(r)
    out: dict[str, list[dict]] = defaultdict(list)
    for (exp, ident), rs in sorted(groups.items()):
        entry = {"config": flatten(json.loads(ident)), "n": len(rs)}
        for metric in ("top1", "mean_class_acc", "val_top1"):
            vals = [r["metrics"].get(metric) for r in rs if r["metrics"].get(metric) is not None]
            entry[metric] = (float(np.mean(vals)), float(np.std(vals))) if vals else None
        out[exp].append(entry)
    return out


def fmt(stat, n: int) -> str:
    if stat is None:
        return "—"
    return f"{stat[0]:.2f}" if n == 1 else f"{stat[0]:.2f} ± {stat[1]:.2f}"


def varying_keys(entries: list[dict]) -> list[str]:
    keys = sorted({k for e in entries for k in e["config"]})
    # 只在部分配置里存在的字段（如零样本没有 lr）不算变化
    return [k for k in keys if len({json.dumps(e["config"][k]) for e in entries if e["config"].get(k) is not None}) > 1]


def _sort_key(v):
    return (0, v, "") if isinstance(v, (int, float)) else (1, 0, str(v))


def detail_table(entries: list[dict]) -> str:
    cols = varying_keys(entries)
    show_val = any(e["val_top1"] for e in entries)
    head = cols + ["top-1 (%)", "mean class (%)"] + (["val top-1 (%)"] if show_val else []) + ["种子数"]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for e in sorted(entries, key=lambda e: [_sort_key(e["config"].get(c)) for c in cols]):
        cells = ["—" if e["config"].get(c) is None else str(e["config"][c]) for c in cols]
        cells += [fmt(e["top1"], e["n"]), fmt(e["mean_class_acc"], e["n"])]
        cells += [fmt(e["val_top1"], e["n"])] if show_val else []
        cells.append(str(e["n"]))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pivot_tables(entries: list[dict]) -> list[str]:
    var = varying_keys(entries)
    if "num_frames" not in var:
        return []
    row_key = next((k for k in PIVOT_ROWS if k in var), None)
    if row_key is None:
        return []
    rest = [k for k in var if k not in ("num_frames", row_key)]
    tables = []
    by_rest: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        by_rest[json.dumps({k: e["config"].get(k) for k in rest}, sort_keys=True)].append(e)
    for rest_json, es in sorted(by_rest.items()):
        cells = {(e["config"].get(row_key), e["config"]["num_frames"]): e for e in es}
        rows = sorted({k[0] for k in cells}, key=_sort_key)
        frames = sorted({k[1] for k in cells})
        best = {n: max((cells[(r, n)]["top1"][0], str(r)) for r in rows if (r, n) in cells)[1] for n in frames}
        title = f"top-1 (%)：{row_key} × 帧数"
        rest_desc = ", ".join(f"{k}={v}" for k, v in json.loads(rest_json).items())
        lines = [f"**{title}**" + (f"（{rest_desc}）" if rest_desc else ""), "",
                 f"| {row_key} \\ 帧数 | " + " | ".join(str(n) for n in frames) + " |",
                 "|---" * (len(frames) + 1) + "|"]
        for r in rows:
            row = []
            for n in frames:
                e = cells.get((r, n))
                if e is None:
                    row.append("—")
                else:
                    text = fmt(e["top1"], e["n"])
                    row.append(f"**{text}**" if best[n] == str(r) and len(rows) > 1 else text)
            lines.append(f"| {r} | " + " | ".join(row) + " |")
        tables.append("\n".join(lines))
    return tables


def common_settings(entries: list[dict]) -> str:
    var = set(varying_keys(entries))
    fixed: dict = {}
    for e in entries:
        for k, v in e["config"].items():
            if k not in var and v not in (None, {}, 0, ""):
                fixed.setdefault(k, v)
    return "固定设置: " + ", ".join(f"{k}={v}" for k, v in sorted(fixed.items()))


def render(results_dir: Path, experiment: str | None = None) -> str:
    agg = aggregate(load_records(results_dir, experiment))
    if not agg:
        return "没有运行记录。\n"
    parts = ["<!-- 由 python -m actionrec.eval.summarize 生成，请勿手改 -->"]
    for exp, entries in agg.items():
        parts += [f"## {exp}", common_settings(entries), detail_table(entries), *pivot_tables(entries)]
    return "\n\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--experiment", default=None)
    ap.add_argument("--out", type=Path, default=None, help="同时写入 Markdown 文件")
    args = ap.parse_args(argv)
    text = render(args.results_dir, args.experiment)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
