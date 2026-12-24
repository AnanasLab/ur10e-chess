import json, gzip
from pathlib import Path
import argparse
import cv2, numpy as np
from scipy.spatial.transform import Rotation
from data import NAMES, rle, read
from scenes import g, pose, cams
from position import resolve, raw


def decode(m):
    vals = []
    p = 0
    s = m["counts"]
    while p < len(s):
        v = 0
        k = 0
        while True:
            c = ord(s[p]) - 48
            p += 1
            v |= (c & 31) << (5 * k)
            k += 1
            if c & 32 == 0:
                if c & 16:
                    v |= (-1) << (5 * k)
                break
        if len(vals) > 2:
            v += vals[-2]
        vals.append(v)
    return np.repeat(np.arange(len(vals)) % 2, vals).reshape(m["size"], order="F")


def verify(root):
    from collections import Counter

    seen = set()
    views = Counter()
    clock = []
    sl = Counter()
    for m in sorted(root.glob("*.jsonl.gz")):
        jobs = list(read(m))
        j = jobs[0]
        i = j["scene"]
        assert i not in seen
        seen.add(i)
        assert len(jobs) == 6
        B, C = np.array(j["T_world_board"]), np.array(j["T_world_clock"])
        assert g.collision(B, C) is None
        for k in jobs:
            views[k["view"]] += 1
            assert k["size"] == cams[k["camera"]]["size"]
        sl["valid" if i % 10 == 0 else "test" if i % 10 == 1 else "train"] += 1
        t = np.linalg.inv(B) @ C
        gap = abs(t[0, 3]) - 0.21625 - 0.07 * abs(t[0, 0]) - 0.0465 * abs(t[0, 1])
        angle = np.degrees(np.arccos(min(1, abs(t[0, 1]))))
        clock.append([gap * 1000, t[1, 3] * 1000, angle])
    rt = root / "pilot-data"
    annotations = images = 0
    for split in ["train", "valid", "test"]:
        coco = json.loads((rt / split / "_annotations.coco.json").read_text())
        images += len(coco["images"])
        for ann in coco["annotations"]:
            mask = decode(ann["segmentation"]).astype("uint8")
            assert (
                mask.sum() == ann["area"]
                and list(cv2.boundingRect(mask)) == ann["bbox"]
            )
            assert 1 <= ann["category_id"] <= len(NAMES)
            annotations += 1
    mask = np.ones((20, 25), "uint8")
    mask[5:11, 7:14] = 0
    assert np.array_equal(mask, decode(rle(mask)))
    import chess

    prev = chess.Board()
    nxt = prev.copy()
    nxt.push_uci("e2e4")
    symbols = "PNBRQKpnbrqk"
    d = dict(
        white_turn=False,
        pieces={
            s: dict(symbol=k, probs=np.eye(12)[symbols.index(k)])
            for s, k in raw(nxt).items()
        },
    )
    b, err = resolve(d, prev)
    assert not err and b.fen() == nxt.fen()
    del d["pieces"]["e4"]
    assert resolve(d, prev)[0] is None
    return dict(
        scenes=len(seen),
        views=dict(views),
        split=dict(sl),
        clock_min=np.min(clock, axis=0).tolist(),
        clock_max=np.max(clock, axis=0).tolist(),
        pilot_inputs=images,
        pilot_masks=annotations,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.root), indent=2))
