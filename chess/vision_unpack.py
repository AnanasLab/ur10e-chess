"""Decode compact RGB crops and rectify them with the same per-frame estimator."""

import argparse, json, cv2, numpy as np
from pathlib import Path
import vision as v


def samples(f):
    d = np.load(f)
    cal = json.loads((v.HERE / "vision_cal.json").read_text())
    for k in ("clock", "board"):
        cal[k] = np.array(cal[k]) - [380, 90]
    for jpg, y, side in zip(d["jpg"], d["labels"], d["side"]):
        rgb = cv2.imdecode(jpg, 1)
        yield (*v.patches(rgb, cal)[:2], y, side)


def unpack(src, out):
    out.mkdir(exist_ok=True, parents=True)
    for f in sorted(src.glob("*.npz")):
        if (out / f.name).exists():
            continue
        np.savez(
            out / f.name,
            **dict(
                zip(
                    ["chips", "clock", "labels", "side"],
                    map(np.stack, zip(*samples(f))),
                )
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    unpack(**vars(a))
