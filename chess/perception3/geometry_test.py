"""Oracle measurements isolate projection/fusion errors before training."""

from pathlib import Path
import argparse, json, numpy as np, cv2
from data import SYMS, clock_refs, project
from measure import board, fuse, clock
from refiner import CLS, K


def test(root):
    groups = {}
    for f in sorted((root / "raw").glob("*.json")):
        j = json.loads(f.read_text())
        rgb = cv2.imread(str(f.with_suffix(".jpg")))[:, :, ::-1]
        ids = cv2.imread(str(f.with_name(f.stem + "-id.png")), 0)
        if j["view"] == "close":
            continue
        objects = []
        meas = []
        cl = []
        for k, o in j["objects"].items():
            if o["area"] < 12:
                continue
            d = dict(name=o["name"], mask=ids == int(k), score=1.0)
            if o["name"] in SYMS:
                p = np.zeros((K, 2))
                p[0] = o["base"]
                p[1:3] = o.get("axis", [o["base"]] * 2)
                prob = np.zeros(len(CLS))
                prob[CLS.index(o["name"])] = 1
                meas.append(dict(points=p, probs=prob, full=o["full"], score=1.0))
            if o["name"] == "clock":
                p = np.zeros((K, 2))
                p[3:11] = o["refs"]
                p[11:] = o["contacts"]
                st = np.eye(3)[o["state"]]
                cl.append((j, p, st))
            objects.append(d)
        groups.setdefault(j["scene"], []).append(((j, rgb, objects), (j, meas), cl))
    ans = []
    for scene, rows in groups.items():
        try:
            B = board([r[0] for r in rows])
            j = rows[0][0][0]
            delta = np.linalg.inv(j["T_world_board"]) @ B
            result = fuse([r[1] for r in rows], B)
            masks = [r for r in rows if any(o["name"] == "board" for o in r[0][2])]
            row = dict(
                scene=scene,
                views=len(masks),
                board_mm=1000 * np.linalg.norm(delta[:3, 3]),
                board_deg=float(np.degrees(np.arctan2(delta[1, 0], delta[0, 0]))),
                duplicates=result["duplicates"],
            )
            try:
                c = clock(sum([r[2] for r in rows], []), B)
                row["clock_mm"] = 1000 * np.linalg.norm(
                    c["C"][:3, 3] - np.array(j["T_world_clock"])[:3, 3]
                )
            except ValueError as e:
                row["clock_state"] = str(e)
            expected = {
                o["square"]: o["name"] for o in j["objects"].values() if o.get("square")
            }
            got = {s: o["symbol"] for s, o in result["pieces"].items()}
            row["wrong"] = {
                s: [expected.get(s), got.get(s)]
                for s in sorted(set(got) | set(expected))
                if expected.get(s) != got.get(s)
            }
        except Exception as e:
            row = dict(scene=scene, error=repr(e))
        ans.append(row)
    return ans


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(json.dumps(test(args.root), indent=2))
