"""Losslessly compress completed replay's auxiliary ID buffers. Camera RGB remains in place."""

import argparse, gzip, hashlib, json, os
from pathlib import Path


def archive(root):
    run = json.loads((root / "result.json").read_text())
    last = run["completed"]
    before = after = 0
    count = 0
    for f in root.glob("*.npy"):
        if int(f.name[:2]) >= last:
            continue
        old = f.read_bytes()
        dst = f.with_suffix(".npy.gz")
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(old, compresslevel=3, mtime=0))
        if (
            hashlib.sha256(gzip.decompress(tmp.read_bytes())).digest()
            != hashlib.sha256(old).digest()
        ):
            raise IOError(f)
        tmp.replace(dst)
        f.unlink()
        before += len(old)
        after += dst.stat().st_size
        count += 1
    return count, before, after


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    print(archive(p.parse_args().root))
