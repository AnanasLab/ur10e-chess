"""Package rendered RGB, instance IDs and projected CAD landmarks for both networks."""

from pathlib import Path
import sys, json, gzip, argparse, functools
import cv2, numpy as np

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P / "variable/v2"))
import training_inputs as tf

SYMS = "PNBRQKpnbrqk"
NAMES = ["board", "clock", "rocker", "gripper", "obstacle", *SYMS]
CATS = [
    {"id": i + 1, "name": k, "supercategory": "object"} for i, k in enumerate(NAMES)
]
CORNERS = np.array(
    [
        [-0.216, 0.20975, 0],
        [0.216, 0.20975, 0],
        [0.216, -0.20975, 0],
        [-0.216, -0.20975, 0],
    ]
)


# Clock housing reference points, measured in the LEAP assembly frame.
@functools.lru_cache(None)
def vertices(name):
    return np.unique(
        np.fromfile(P / "variable/v2" / f"{name}.stl", dtype="(4,3)f4,u2", offset=84)[
            "f0"
        ][:, 1:].reshape(-1, 3),
        axis=0,
    )


def clock_refs():
    v = vertices("leap/housing")
    lo, hi = v.min(0), v.max(0)
    return np.array(
        [
            v[np.argmin(np.linalg.norm(v - [x, y, z], axis=1))]
            for z in [lo[2], hi[2]]
            for y in [lo[1], hi[1]]
            for x in [lo[0], hi[0]]
        ]
    )


def project(j, T, xyz):
    M = np.linalg.inv(j["T_world_cam"]) @ T
    v = np.einsum(
        "ij,kj->ki", np.array(j["K"]), np.einsum("ij,kj->ki", M[:3, :3], xyz) + M[:3, 3]
    )
    if v[:, 2].min() <= 0.005:
        return None
    return v[:, :2] / v[:, 2:]


def table_crops(camera, B):
    """Project visible portions of the measured tabletop beside the two files."""
    from scenes import g

    poly = np.asarray(g.data["tables"]["working_surface"])
    pts = (
        np.c_[poly, np.zeros(len(poly)), np.ones(len(poly))]
        @ (np.linalg.inv(B) @ g.plane).T
    )
    w, h = camera["size"]
    result = []
    for sign in [-1, 1]:
        # Clip the actual tabletop polygon against the physical side of the board.
        xy = []
        s = pts[-1, :2]
        for p in pts[:, :2]:
            a, b = sign * s[0] - 0.21625, sign * p[0] - 0.21625
            if (a >= 0) != (b >= 0):
                xy.append(s + a / (a - b) * (p - s))
            if b >= 0:
                xy.append(p)
            s = p
        if len(xy) < 3:
            continue
        xy = np.asarray(xy)
        footprint = np.vstack([np.c_[xy, np.full(len(xy), z)] for z in [-0.03, 0.068]])
        uv = project(camera, B, footprint)
        if uv is None:
            continue
        lo = np.maximum(uv.min(0), 0)
        hi = np.minimum(uv.max(0), [w - 1, h - 1])
        if (hi - lo).min() > 24:
            result.append(
                (
                    "table-" + ("a" if sign < 0 else "h"),
                    tf.square_crop([lo, hi], 768, 0.025),
                )
            )
    return result


def rle(mask):
    # COCO signed LEB5 with differential encoding, preserves interior holes.
    x = mask.ravel(order="F")
    idx = np.flatnonzero(x[1:] != x[:-1]) + 1
    runs = np.diff(np.r_[0, idx, len(x)]).tolist()
    if x[0]:
        runs.insert(0, 0)
    buf = []
    for i, v in enumerate(runs):
        if i > 2:
            v -= runs[i - 2]
        while True:
            c = v & 31
            v >>= 5
            more = v != (-1 if c & 16 else 0)
            buf.append(chr(48 + c + (32 if more else 0)))
            if not more:
                break
    return {"size": list(mask.shape), "counts": "".join(buf)}


def save(path, s):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, separators=(",", ":"), allow_nan=False))
    tmp.replace(path)


def transform(M, pts):
    return tf.map_points(M, pts)


def boxof(p):
    return np.r_[p.min(0), p.max(0)].tolist()


def frames(j, root):
    path = Path(j["output"])
    rgb = cv2.imread(str(path))
    ids = np.load(path.with_suffix(".npy"))
    if rgb is None or ids.shape != rgb.shape[:2]:
        raise ValueError(path)
    split = ["valid", "test"][j["scene"] % 10] if j["scene"] % 10 < 2 else "train"
    folder = root / split
    folder.mkdir(parents=True, exist_ok=True)
    h, w = ids.shape
    n = 768
    base = folder / path.stem
    # Full-res images are retained once for the crop refiner.
    raw = root / "raw"
    raw.mkdir(exist_ok=True)
    rawfile = raw / (path.stem + ".jpg")
    idfile = raw / (path.stem + "-id.png")
    if not cv2.imwrite(
        str(rawfile), rgb, [cv2.IMWRITE_JPEG_QUALITY, 96]
    ) or not cv2.imwrite(str(idfile), ids):
        raise IOError(raw)
    B = np.array(j["T_world_board"])
    C = np.array(j["T_world_clock"])
    R = np.eye(4)
    a = j["tilt"]
    R[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    R[:3, 3] = [0, 0.024, 0.03991]
    info = {}
    for k, p in enumerate(j["pieces"], 10):
        pts = project(j, p["T"], vertices("metric/" + p["symbol"].lower()))
        basept = project(j, p["T"], [[0, 0, 0]])
        if pts is None:
            continue
        o = {
            "name": p["symbol"],
            "base": basept[0].tolist(),
            "full": boxof(pts),
            "square": p.get("square"),
        }
        if p["symbol"].lower() == "n":
            o["axis"] = project(
                j, p["T"], [[-0.010, 0, 0.048], [0.016, 0, 0.048]]
            ).tolist()
        from silhouette import target

        if np.any(ids == k):
            o["visible_fraction"], o["base_on_visible_mask"] = target(
                P,
                j,
                np.array(p["T"]),
                "metric/" + p["symbol"].lower(),
                ids == k,
                basept[0],
            )
        info[k] = o
    pts = project(j, C, clock_refs())
    if pts is not None:
        info[3] = {
            "name": "clock",
            "refs": pts.tolist(),
            "contacts": project(
                j, C @ R, [[-0.036, 0, 0.008], [0.036, 0, 0.008]]
            ).tolist(),
            "state": int(np.sign(a)) + 1,
            "readable": bool((ids == 4).sum() >= 24),
        }
    for k, name in [(1, "board"), (4, "rocker"), (5, "gripper"), (6, "obstacle")]:
        info[k] = {"name": name}
    for k, o in info.items():
        v = (ids == k).astype(np.uint8)
        a, b, c, e = cv2.boundingRect(v)
        o["visible"] = [a, b, a + c, b + e]
        o["area"] = int(v.sum())
    save(
        raw / (path.stem + ".json"),
        dict(
            scene=j["scene"],
            split=split,
            camera=j.get("camera", j["view"]),
            view=j["view"],
            objects=info,
            K=j["K"],
            T_world_cam=j["T_world_cam"],
            T_world_board=j["T_world_board"],
            T_world_clock=j["T_world_clock"],
        ),
    )
    corners = project(j, B, CORNERS)
    specs = [("full", tf.square_crop([[0, 0], [w - 1, h - 1]], n, 0))]
    if j["view"] == "aligned" and corners is not None:
        specs.append(("board", tf.board_crop(corners)))
    if j["view"] in ("left", "right", "shoulder_down") and corners is not None:
        high = project(j, B, CORNERS + [0, 0, 0.098])
        if high is not None:
            specs.append(("board", tf.square_crop(np.vstack([corners, high]), n, 0.06)))
    if j["view"] == "shoulder_down":
        specs.extend(table_crops(j, B))
    for mode, M in specs:
        im = cv2.warpPerspective(rgb, M, (n, n), borderValue=(114, 114, 114))
        idx = tf.map_mask(ids, M, n)
        file = base.name + "-" + mode + ".jpg"
        if not cv2.imwrite(str(folder / file), im, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise IOError(file)
        anns = []
        for k, o in info.items():
            m = (idx == k).astype(np.uint8)
            area = int(m.sum())
            if area < 4:
                continue
            anns.append(
                dict(
                    category_id=NAMES.index(o["name"]) + 1,
                    bbox=list(cv2.boundingRect(m)),
                    area=area,
                    segmentation=rle(m),
                    iscrowd=0,
                )
            )
        yield split, dict(file_name=file, width=n, height=n), anns


def package(jobs, root):
    splits = {
        k: dict(categories=CATS, images=[], annotations=[])
        for k in ["train", "valid", "test"]
    }
    n = 0
    for j in jobs:
        for split, im, anns in frames(j, root):
            s = splits[split]
            im["id"] = len(s["images"]) + 1
            s["images"].append(im)
            for ann in anns:
                ann.update(id=len(s["annotations"]) + 1, image_id=im["id"])
                s["annotations"].append(ann)
        n += 1
    for k, s in splits.items():
        (root / k).mkdir(parents=True, exist_ok=True)
        save(root / k / "_annotations.coco.json", s)
    print(
        n,
        {k: (len(s["images"]), len(s["annotations"])) for k, s in splits.items()},
        flush=True,
    )


def read(p):
    with gzip.open(p, "rt") if p.suffix == ".gz" else p.open() as f:
        yield from map(json.loads, f)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("jobs", nargs="+", type=Path)
    v = a.parse_args()
    package((j for f in v.jobs for j in read(f)), v.out)
