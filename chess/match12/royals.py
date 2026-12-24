"""Resolve king and queen by projected outline in both cameras, independently per frame."""

from common import *
import envelopes as env
from functools import lru_cache


@lru_cache(None)
def triangles(k):
    t = np.fromfile(env.V2 / "metric" / f"{k}.stl", offset=84, dtype="3f,(3,3)f,u2")[
        "f1"
    ].astype("f")
    return np.unique(t.reshape(-1, 3), axis=0)


def outline(camera, points):
    T = np.linalg.inv(camera["T"])
    p = np.einsum("ij,kj->ik", points, T[:3, :3]) + T[:3, 3]
    uv = cv2.projectPoints(
        p, np.zeros(3), np.zeros(3), np.array(camera["K"]), np.array(camera["D"])
    )[0][:, 0]
    origin = np.floor(uv.min(0)).astype(int) - 3
    mask = np.zeros(
        tuple((np.ceil(uv.max(0)).astype(int) - origin + 4)[::-1]), np.uint8
    )
    return uv, origin, mask


def score(k, o, B, cam, dist):
    t = triangles(k)
    p = np.einsum("ij,kj->ik", t, B[:3, :3]) + world(B, [o["x"], o["y"], 0])
    uv, origin, mask = outline(cam, p)
    uv = np.rint(uv - origin).astype("i")
    for z in np.arange(0, 0.098, 0.002):
        pts = uv[abs(t[:, 2] - z) < 0.002]
        if len(pts) > 2:
            cv2.fillConvexPoly(mask, cv2.convexHull(pts), 1)
    # Join adjacent rings across sparse axial intervals.
    levels = np.unique(np.floor(t[:, 2] * 500).astype(int))
    groups = np.floor(t[:, 2] * 500).astype(int)
    for a, b in zip(levels, levels[1:]):
        pts = uv[(groups == a) | (groups == b)]
        if len(pts) > 2:
            cv2.fillConvexPoly(mask, cv2.convexHull(pts), 1)
    edge = (
        max(
            cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
            key=cv2.contourArea,
        )[:, 0]
        + origin
    )
    return min(
        np.minimum(5, dist[edge[:, 1] + y, edge[:, 0] + x]).mean()
        + 0.035 * (x * x + y * y)
        for x in range(-4, 5)
        for y in range(-4, 5)
    )


def resolve(ims, d):
    maps = [
        cv2.distanceTransform(
            255 - cv2.Canny(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), 26, 65),
            cv2.DIST_L2,
            5,
        )
        for im in ims
    ]
    out = dict(d, pieces={s: dict(o) for s, o in d["pieces"].items()})
    for k, q in [("K", "Q"), ("k", "q")]:
        items = [o for o in out["pieces"].values() if o["symbol"] in (k, q)]
        if len(items) != 2:
            continue
        cost = np.array(
            [
                [
                    sum(
                        score(l, o, d["B"], cams[c], dist)
                        for c, dist in zip(["wrist", "shoulder_down"], maps)
                    )
                    for l in "kq"
                ]
                for o in items
            ]
        )
        king = int(np.argmin(cost[:, 0] - cost[:, 1]))
        items[king]["symbol"] = k
        items[1 - king]["symbol"] = q
    return out


def measured(ims, d):
    # Remove only pieces the arm previously observed and put aside.
    from view import predict, model

    z = predict.logits(
        cv2.undistort(
            ims[0], np.array(cams["wrist"]["K"]), np.array(cams["wrist"]["D"])
        ),
        d["B"],
        model("video"),
    )
    pool = list("." * 64 + "PPPPPPPPNNBBRRQKppppppppnnbbrrqk")
    for o in d["reserved"]:
        if o["symbol"] in pool:
            pool.remove(o["symbol"])
    labels = np.array([predict.SYMS.index(k) for k in pool])
    cost = -z[:, labels].copy()
    cost[np.ix_(np.r_[0:8, 56:64], np.flatnonzero((labels == 1) | (labels == 7)))] = (
        np.inf
    )
    rows, cols = predict.linear_sum_assignment(cost)
    pieces = {
        predict.NAMES[i]: dict(
            symbol=pool[c],
            x=float(predict.XY[i, 0] + 0.005 * z[i, 13]),
            y=float(predict.XY[i, 1] + 0.005 * z[i, 14]),
            yaw=float(np.arctan2(z[i, 16], z[i, 15])),
        )
        for i, c in zip(rows, cols)
        if pool[c] != "."
    }
    return resolve(ims, dict(d, pieces=pieces))
