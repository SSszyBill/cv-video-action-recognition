"""多连接分段下载，支持断点续传和 SHA-256 校验（只用标准库）。

单连接被限速时用它代替 curl:
    python scripts/fetch.py URL OUT --size 字节数 --sha256 校验值 [--workers 12]

分段文件放在 OUT.parts/ 里，中断后重跑只下载缺的部分。
如果 OUT 已经存在但不完整（例如之前 curl 下了一半），会被当作开头部分复用。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CHUNK = 16 * 1024 * 1024
USER_AGENT = "python-fetch/1.0"


def download_range(url: str, start: int, end: int, part: Path, progress: list, lock: threading.Lock) -> None:
    """把 [start, end] 字节写入 part；part 已有内容时从断点继续。"""
    want = end - start + 1
    for attempt in range(1, 21):
        have = part.stat().st_size if part.exists() else 0
        if have >= want:
            return
        req = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end}", "User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, "ab") as f:
                if resp.status != 206:
                    raise RuntimeError(f"服务器不支持分段下载（HTTP {resp.status}）")
                while block := resp.read(256 * 1024):
                    f.write(block)
                    with lock:
                        progress[0] += len(block)
        except RuntimeError:
            raise
        except Exception as e:  # 网络抖动：等一会儿重试
            time.sleep(min(30, 2 * attempt))
            if attempt == 20:
                raise RuntimeError(f"分段 {start}-{end} 重试 20 次仍失败: {e}") from e


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("out", type=Path)
    ap.add_argument("--size", type=int, required=True, help="文件总字节数")
    ap.add_argument("--sha256", default="", help="下载完后校验")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    out: Path = args.out
    if out.exists() and out.stat().st_size == args.size and (not args.sha256 or sha256_of(out) == args.sha256):
        print(f"{out} 已存在且完整，跳过")
        return

    parts_dir = Path(str(out) + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    # 之前没下完的单个文件当作第 0 段（截到 CHUNK 的整数倍，避免和后面的分段重叠）
    prefix = 0
    if out.exists() and out.stat().st_size < args.size:
        prefix = out.stat().st_size // CHUNK * CHUNK
        if prefix:
            shutil.copyfile(out, parts_dir / "prefix")
            os.truncate(parts_dir / "prefix", prefix)
        out.unlink()
    elif (parts_dir / "prefix").exists():
        # 同样截到 CHUNK 的整数倍，保证和分段的起点对齐
        prefix = (parts_dir / "prefix").stat().st_size // CHUNK * CHUNK
        os.truncate(parts_dir / "prefix", prefix)

    ranges = [(s, min(s + CHUNK, args.size) - 1) for s in range(prefix, args.size, CHUNK)]
    parts = [parts_dir / f"{s:012d}" for s, _ in ranges]
    done = prefix + sum(min(p.stat().st_size, e - s + 1) for p, (s, e) in zip(parts, ranges) if p.exists())
    progress, lock = [done], threading.Lock()
    print(f"下载 {out.name}: 共 {args.size / 1e6:.0f} MB，已有 {done / 1e6:.0f} MB，{args.workers} 个连接")

    stop = threading.Event()

    def report():
        last, t0 = progress[0], time.time()
        while not stop.wait(30):
            now = progress[0]
            speed = (now - last) / (time.time() - t0)
            left = (args.size - now) / speed / 60 if speed > 0 else float("inf")
            print(f"  {now / 1e6:7.0f}/{args.size / 1e6:.0f} MB  {speed / 1e3:6.0f} KB/s  剩余约 {left:.0f} 分钟", flush=True)
            last, t0 = now, time.time()

    threading.Thread(target=report, daemon=True).start()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(download_range, args.url, s, e, p, progress, lock) for (s, e), p in zip(ranges, parts)]
        for fut in as_completed(futures):
            fut.result()
    stop.set()

    tmp = Path(str(out) + ".tmp")
    with open(tmp, "wb") as dst:
        for p in ([parts_dir / "prefix"] if prefix else []) + parts:
            with open(p, "rb") as src:
                shutil.copyfileobj(src, dst)
    if tmp.stat().st_size != args.size:
        sys.exit(f"大小不对: {tmp.stat().st_size} != {args.size}，删除 {parts_dir} 后重试")
    if args.sha256:
        got = sha256_of(tmp)
        if got != args.sha256:
            sys.exit(f"SHA-256 不匹配: {got}，删除 {parts_dir} 后重试")
        print("SHA-256 校验通过")
    os.replace(tmp, out)
    shutil.rmtree(parts_dir)
    print(f"完成: {out}")


if __name__ == "__main__":
    main()
