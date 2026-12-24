"""Balance render sources by sampling chunks, with no overlap between splits."""

import argparse, json
from pathlib import Path


def mix(src, out, base, matched, photo, repeat, val_photo=10):
    out.mkdir(exist_ok=True, parents=True)
    jobs = [(f, 1) for f in sorted(src.glob("train75_*.npz"))[:base]]
    jobs.extend((f, 1) for f in sorted(src.glob("trainmatch*.npz"))[:matched])
    jobs.extend((f, repeat) for f in sorted(src.glob("train_photo*.npz"))[:photo])
    jobs.extend((f, 1) for f in sorted(src.glob("val91_*.npz")))
    jobs.extend((f, 1) for f in sorted(src.glob("val_photo*.npz"))[:val_photo])
    for f, n in jobs:
        for i in range(n):
            target = out / (f.stem + f"_{i}.npz")
            if not target.exists():
                target.symlink_to(f.resolve())
    (out / "sources.json").write_text(
        json.dumps({f.name: n for f, n in jobs}, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    for k, n in [("base", 12), ("matched", 8), ("photo", 2000), ("repeat", 4)]:
        p.add_argument("--" + k, type=int, default=n)
    p.add_argument("--val-photo", type=int, default=10)
    mix(**vars(p.parse_args()))
