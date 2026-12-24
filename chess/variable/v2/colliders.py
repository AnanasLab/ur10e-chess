"""Conservative collision test in the calibrated tabletop frame, metres."""

import sys, json, itertools
from pathlib import Path
import numpy as np, cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import plane, apply, ROOT

file = Path(__file__).with_name("colliders.json")


def hull(v):
    return cv.convexHull(np.float32(v[:, :2]))[:, 0]


def build(path):
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation

    meshes = json.load(open(path))
    for g in json.load(open(ROOT / "live/world.json")):
        v = (
            np.asarray(g["vertices"])
            if "vertices" in g
            else np.array(list(itertools.product([-1, 1], repeat=3))) * g["size"] / 2
        )
        meshes["live/" + g["name"]] = apply(
            np.linalg.inv(plane), v @ Rotation.from_quat(g["q"]).as_matrix().T + g["p"]
        )
    result = {"tables": {}, "obstacles": {}, "inside": []}
    for k, vs in meshes.items():
        v = np.asarray(vs)
        if k.endswith("working_surface"):
            result["tables"][k] = hull(v).tolist()
            continue
        if v[:, 2].max() <= 0 or v[:, 2].min() > 0.126 or len(v) < 3:
            continue
        if np.linalg.matrix_rank(v - v.mean(0)) == 3:
            faces = ConvexHull(v).simplices
            a = v[faces].reshape(-1, 3)
            b = v[np.roll(faces, 1, 1)].reshape(-1, 3)
            cuts = []
            for z in [0, 0.126]:
                ix = (a[:, 2] < z) & (b[:, 2] > z) | (a[:, 2] > z) & (b[:, 2] < z)
                cuts.append(
                    a[ix]
                    + (b[ix] - a[ix])
                    * ((z - a[ix, 2]) / (b[ix, 2] - a[ix, 2]))[:, None]
                )
            v = np.vstack([v[(v[:, 2] >= 0) & (v[:, 2] <= 0.126)], *cuts])
        if len(v) < 3:
            continue
        p = hull(v)
        if cv.contourArea(p) == 0:
            continue
        result["obstacles"][k] = p.tolist()
        if k in ("guard_near", "guard_far", "Clear span outside", "Clear span robot"):
            edges = p - np.roll(p, 1, 0)
            d = edges[np.linalg.norm(edges, axis=1).argmax()]
            n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
            if p.mean(0) @ n < 0:
                n = -n
            result["inside"].append([k, n.tolist(), float((p @ n).min())])
    assert len(result["inside"]) == 4 and len(result["tables"]) == 2
    file.write_text(json.dumps(result))


if __name__ == "__main__":
    build(sys.argv[1])
