"""Table support and separating-axis test. Also runs inside Blender without OpenCV."""

import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
layout = json.loads((HERE.parents[1] / "layout.json").read_text())
plane = np.array(layout["board"])
plane[:3, 3] = layout["table"]
inverse = np.linalg.inv(plane)
data = json.loads((HERE / "colliders.json").read_text())
obs = [(k, np.asarray(p)) for k, p in data["obstacles"].items()]
lo = np.array([p.min(0) for k, p in obs])
hi = np.array([p.max(0) for k, p in obs])


def rect(T, x, y):
    m = inverse @ T
    return np.array([[-x, -y], [x, -y], [x, y], [-x, y]]) @ m[:2, :2].T + m[:2, 3]


def axes(p):
    d = p - np.roll(p, 1, 0)
    return np.column_stack((-d[:, 1], d[:, 0]))


def overlaps(p, q):
    n = np.vstack((axes(p), axes(q))).T
    a, b = np.einsum("ij,jk->ik", p, n), np.einsum("ij,jk->ik", q, n)
    return not np.any((a.max(0) < b.min(0)) | (b.max(0) < a.min(0)))


def sample_clock(board, rng, side=None):
    """Place LEAP beside file a or h. Its display faces local minus Y."""
    if side is None:
        side = rng.choice([-1, 1])
    gap = rng.uniform(0.020, 0.180)
    y = rng.uniform(-0.200, 0.200)
    while True:
        angle = -side * np.pi / 2 + np.deg2rad(rng.uniform(-30, 30))
        c, s = np.cos(angle), np.sin(angle)
        extent = 0.070 * abs(c) + 0.0465 * abs(s)
        x = side * (0.21625 + extent + gap)
        # The display normal must intersect the side of the board.
        if abs(y - (side * 0.21625 - x) * c / s) <= 0.210:
            break
    return board @ np.array([
        [c, -s, 0, x],
        [s, c, 0, y],
        [0, 0, 1, -0.030],
        [0, 0, 0, 1],
    ])


def collision(B, C):
    # The slab from 0 to 126 mm contains the board, pieces and clock.
    if not np.isfinite([B, C]).all():
        return "invalid transform"
    b = rect(B, 0.21625, 0.210)
    c = rect(C, 0.070, 0.0465)
    if overlaps(b, c):
        return "board/clock"
    for name, p in [("board", b), ("clock", c)]:
        for k, q in data["tables"].items():
            q = np.asarray(q)
            n = axes(q).T
            a, b = np.einsum("ij,jk->ik", p, n), np.einsum("ij,jk->ik", q, n)
            if (a.min(0) < b.min(0)).any() or (a.max(0) > b.max(0)).any():
                return name + "/" + k
        for k, n, h in data["inside"]:
            if (p @ n).max() >= h:
                return name + "/" + k
        for i in np.flatnonzero(((lo <= p.max(0)) & (hi >= p.min(0))).all(1)):
            k, q = obs[i]
            if overlaps(p, q):
                return name + "/" + k
    return None
