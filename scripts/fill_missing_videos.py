"""补齐镜像里缺失的 HMDB51 视频。

download_hmdb51.sh 用的镜像（约 2.1 GB）缺了 95 个视频，其中 71 个是官方 split 1 要用的。
另一个镜像 MichiganNLP/hmdb 的 hmdb51_org.zip 是完整的，但有 4.2 GB。
这里只读它末尾的 zip 文件目录，再按偏移逐个下载缺的视频（总共约 23 MB），
解压后用 CRC32 校验，写到 data/hmdb51/extra/<类别>/<视频>.avi。

用法（在 download_hmdb51.sh 之后运行）:
    python scripts/fill_missing_videos.py [--split 1]
"""

from __future__ import annotations

import argparse
import struct
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from actionrec.data.hmdb51 import build_manifest  # noqa: E402

URL = "https://huggingface.co/datasets/MichiganNLP/hmdb/resolve/main/hmdb51_org.zip"
TOTAL = 4246812958
TAIL = 2_000_000  # 文件目录约 1.8 MB


def get_range(start: int, end: int) -> bytes:
    for attempt in range(1, 11):
        req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}", "User-Agent": "python-fetch/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) == end - start + 1:
                return data
        except Exception:
            pass
        time.sleep(2 * attempt)
    raise RuntimeError(f"下载 {start}-{end} 失败")


def read_central_directory() -> dict[str, dict]:
    """返回 {'类别/文件名': 条目信息}。只支持非 ZIP64 的普通 zip（这个文件就是）。"""
    tail = get_range(TOTAL - TAIL, TOTAL - 1)
    base = TOTAL - TAIL
    i = tail.rfind(b"PK\x05\x06")
    _, _, _, count, _, cd_off = struct.unpack("<HHHHII", tail[i + 4 : i + 20])
    p = cd_off - base
    entries = {}
    for _ in range(count):
        if tail[p : p + 4] != b"PK\x01\x02":
            raise RuntimeError("zip 文件目录格式不对")
        method, = struct.unpack("<H", tail[p + 10 : p + 12])
        crc, comp, usize = struct.unpack("<III", tail[p + 16 : p + 28])
        nlen, elen, clen = struct.unpack("<HHH", tail[p + 28 : p + 34])
        off, = struct.unpack("<I", tail[p + 42 : p + 46])
        name = tail[p + 46 : p + 46 + nlen].decode("utf-8", "replace")
        p += 46 + nlen + elen + clen
        parts = name.split("/")
        if name.endswith(".avi") and len(parts) >= 2:
            entries.setdefault(f"{parts[0]}/{parts[-1]}", dict(method=method, crc=crc, comp=comp, usize=usize, off=off))
    return entries


def fetch_member(e: dict) -> bytes:
    # 本地文件头 30 字节 + 文件名 + 扩展字段，长度以本地头为准；多取 1 KB 余量
    head = get_range(e["off"], e["off"] + 29)
    nlen, elen = struct.unpack("<HH", head[26:30])
    start = e["off"] + 30 + nlen + elen
    raw = get_range(start, start + e["comp"] - 1)
    data = zlib.decompress(raw, -15) if e["method"] == 8 else raw
    if len(data) != e["usize"] or zlib.crc32(data) != e["crc"]:
        raise RuntimeError("CRC 校验失败")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=Path("data/hmdb51"))
    ap.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    ap.add_argument("--split", type=int, default=1)
    args = ap.parse_args()

    _, missing = build_manifest(args.data_root, args.splits_dir, args.split)
    if not missing:
        print("没有缺失的视频")
        return
    print(f"缺 {len(missing)} 个视频，读取完整版压缩包的文件目录…")
    entries = read_central_directory()
    absent = [m for m in missing if m not in entries]
    if absent:
        sys.exit(f"完整版里也找不到 {len(absent)} 个，例如 {absent[:3]}")

    out_root = args.data_root / "extra"

    def work(key: str) -> int:
        out = out_root / key
        out.parent.mkdir(parents=True, exist_ok=True)
        data = fetch_member(entries[key])
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(out)
        return len(data)

    print(f"下载 {sum(entries[m]['comp'] for m in missing) / 1e6:.1f} MB…")
    with ThreadPoolExecutor(8) as pool:
        total = sum(pool.map(work, missing))
    print(f"已补齐 {len(missing)} 个视频（{total / 1e6:.1f} MB，CRC 校验通过），位于 {out_root}")


if __name__ == "__main__":
    main()
