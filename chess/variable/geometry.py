"""Metric table coordinates and player assignment. No game history."""

import numpy as np, cv2 as cv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
L = json.loads((ROOT / "layout.json").read_text())
cams = json.loads((ROOT / "live/cameras.json").read_text())
plane = np.array(L["board"])
plane[:3, 3] = L["table"]
PITCH = np.array([0.04423, 0.04454])
NAMES = [f"{f}{r}" for r in range(8, 0, -1) for f in "abcdefgh"]
XY = np.array([[i % 8 - 3.5, 3.5 - i // 8] for i in range(64)]) * PITCH
SYMS = ".PNBRQKpnbrqk"


def pose(x, y, z, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1.0]])


def apply(T, p):
    return np.asarray(p) @ T[:3, :3].T + T[:3, 3]


def project(cam, p):
    t = np.linalg.inv(cam["T"])
    return cv.projectPoints(
        np.ascontiguousarray(p, dtype=float),
        cv.Rodrigues(t[:3, :3])[0],
        t[:3, 3],
        np.array(cam["K"]),
        None,
    )[0][:, 0]


def pinhole(im, cam):
    K = np.array(cam["K"])
    return cv.undistort(im, K, np.array(cam["D"]))


def unproject(cam, uv, h):
    t = np.array(cam["T"])
    a = t[:3, 3]
    n = plane[:3, 2]
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(cam["K"]).T @ t[:3, :3].T
    return a + rays * ((plane[:3, 3] - a) @ n + h) / (rays @ n)[:, None]


def sides(B, C, pressed):
    # Origin is the robot base. Compare rank centres and the two physical pads independently.
    def near(T, p, q):
        a, b = np.linalg.norm(apply(T, [p, q]), axis=1)
        if abs(a - b) < 1e-6:
            raise ValueError("Обе стороны равноудалены")
        return a < b

    white = bool(near(B, [0, -3.5 * PITCH[1], 0], [0, 3.5 * PITCH[1], 0]))
    pad = "left" if near(C, [-0.028, 0.024, 0.048], [0.028, 0.024, 0.048]) else "right"
    if pressed not in ("left", "right"):
        raise ValueError("Не вижу, кто нажал часы")
    return dict(
        robot_white=white,
        robot_pad=pad,
        our_turn=pressed != pad,
        white_turn=white == (pressed != pad),
    )


def patch(im, cam, T, xy, h, span=0.062, n=64):
    # One projective map per height. Batch all square crops into a single remap.
    world = apply(T, np.array([[0, 0, h], [1, 0, h], [1, 1, h], [0, 1, h]]))
    H = cv.getPerspectiveTransform(
        np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), np.float32(project(cam, world))
    )
    y, x = np.mgrid[:n, :n]
    grid = np.stack((x - (n - 1) / 2, (n - 1) / 2 - y), -1) * span / n
    uv = cv.perspectiveTransform(
        np.float32(grid[None] + np.array(xy)[:, None, None, :]).reshape(-1, n, 2), H
    )
    return cv.remap(im, uv, None, cv.INTER_LINEAR).reshape(len(xy), n, n, 3)


def inputs(im, B, xy=XY):
    eye = apply(np.linalg.inv(B), np.asarray(cams["wrist"]["T"])[:3, 3])
    slope = (xy - eye[:2]) / eye[2]
    return np.concatenate(
        [patch(im, cams["wrist"], B, xy, h) for h in (0, 0.05)], 3
    ), np.float32(slope)
