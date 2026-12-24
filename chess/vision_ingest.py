"""Pack Cycles crops in the same format as vision_data. Split by scene, before augmentation."""

import argparse, json, cv2, numpy as np
from pathlib import Path
import vision as v

DIAM = dict(zip("pnbrqk", [26.7, 30, 31, 30, 35, 35]))


def labels(job, cal):
    b = np.linalg.inv(job["T_world_board"])
    y = np.zeros((64, 6), np.float32)
    for p in job["pieces"]:
        t = b @ p["T"]
        symbol = p["symbol"]
        if abs(t[2, 3]) > 0.01:
            continue
        pos = t[:2, 3] / cal["pitch"]
        i = np.argmin(np.linalg.norm(v.XY - pos, axis=1))
        assert np.max(abs(v.XY[i] - pos)) < 0.4 and not y[i, 0]
        y[i] = [
            v.SYMS.index(symbol),
            *((pos - v.XY[i]) * 10),
            *t[:2, 0],
            DIAM[symbol.lower()] / 30,
        ]
    return y, 2 if job["tilt"] == 0 else int(job["tilt"] > 0)


def ingest(manifest, images, out, limit):
    out.mkdir(exist_ok=True, parents=True)
    cal = json.loads((v.HERE / "vision_cal.json").read_text())
    for i, line in enumerate(manifest.read_text().splitlines()[:limit]):
        job = json.loads(line)
        f = images / Path(job["output"]).name
        split = (
            "test" if i >= 200 or i % 100 < 10 else ("val" if i % 100 < 15 else "train")
        )
        dest = out / f"{split}_photo_{i:05}.npz"
        if dest.exists() or not f.exists():
            continue
        rgb = cv2.imread(str(f))[:, :, ::-1].copy()
        if split == "train":
            rng = np.random.default_rng(job["seed"])
            rgb = cv2.GaussianBlur(rgb, (5, 5), rng.uniform(0.24, 0.78))
            rgb = np.clip(
                rgb.astype(np.float32) + rng.normal(0, rng.uniform(0, 1.3), rgb.shape),
                0,
                255,
            ).astype("uint8")
        jpg = cv2.imencode(".jpg", rgb[90:520, 380:950], [1, 94])[1]
        y, side = labels(job, cal)
        np.savez_compressed(dest, jpg=jpg[None], labels=y[None], side=[side])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("images", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int)
    ingest(**vars(p.parse_args()))
