"""Fetch selected public release assets and verify checksums, without replacing local runs."""
import argparse
import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

BASE = "https://github.com/SSszyBill/cv-video-action-recognition/releases/download/fusion-weights-v1/"


def main():
    with Path("results/fusion_weights.csv").open() as f:
        rows = list(csv.DictReader(f))
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=sorted({r["method"] for r in rows}))
    parser.add_argument("--seed", type=int, choices=[0, 1, 2])
    args = parser.parse_args()
    for row in rows:
        if args.method and row["method"] != args.method:
            continue
        if args.seed is not None and int(row["seed"]) != args.seed:
            continue
        path = Path(row["path"])
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(BASE + path.name, timeout=90) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}. Existing files are never overwritten.")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(data)
        print("Verified", path)


if __name__ == "__main__":
    main()
