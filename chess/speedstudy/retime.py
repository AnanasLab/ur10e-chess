"""Reparameterise the recorded spline. Keep the same path, dwell and press."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

DT = 0.008


def peaks(q, x):
    x = np.pad(x, ((2, 2), (0, 0)), mode="edge")
    return np.array(
        [
            np.linalg.norm(np.diff(x, n=k, axis=0), axis=1).max() / DT**k
            for k in (1, 2, 3)
        ]
        + [np.abs(np.diff(q, axis=0)).max() / DT]
    )


def change(e, acc):
    q = np.array(e["q"])
    x = np.array(e["xyz"])
    old = peaks(q, x)
    # Parameterise by distance with joint motion included near stationary TCP.
    ds = np.maximum(
        np.linalg.norm(np.diff(x, axis=0), axis=1),
        0.05 * np.max(abs(np.diff(q, axis=0)), axis=1),
    )
    s = np.r_[0, np.cumsum(ds)]
    idx = np.r_[True, ds > 1e-10]
    qs = CubicSpline(s[idx], q[idx])
    xs = CubicSpline(s[idx], x[idx])
    grid = np.linspace(0, s[-1], max(30, int(s[-1] / 0.001)))
    h = grid[1]
    curv = np.linalg.norm(xs(grid, 2), axis=1)
    slope = np.max(abs(qs(grid, 1)), axis=1)
    v = np.minimum(
        0.282,
        np.minimum(
            np.deg2rad(45) / np.maximum(slope, 1e-7),
            np.sqrt(0.84 * acc / np.maximum(curv, 1e-6)),
        ),
    )
    v[0] = v[-1] = 0
    for a in (v, v[::-1]):
        for i in range(1, len(a)):
            a[i] = min(a[i], np.sqrt(a[i - 1] ** 2 + 2 * 0.93 * acc * h))
    t = np.r_[0, np.cumsum(2 * h / (v[1:] + v[:-1]))]
    # Smooth progress in time, not joint coordinates. Preserve the path through corners.
    dt = 0.002
    pad = 0.108
    g = np.arange(-pad, t[-1] + pad + dt, dt)
    u = gaussian_filter1d(np.interp(g, t, grid), 0.035 / dt, mode="nearest", truncate=3)
    u[0] = 0
    u[-1] = s[-1]
    n = int(np.ceil((g[-1] - g[0]) / DT))
    for _ in range(6):
        z = np.interp(np.linspace(g[0], g[-1], n + 1), g, u)
        nq, nx = qs(z), xs(z)
        nq[[0, -1]] = q[[0, -1]]
        nx[[0, -1]] = x[[0, -1]]
        p = peaks(nq, nx)
        ratio = max(p[0] / 0.282, np.sqrt(p[1] / acc), p[3] / np.deg2rad(45))
        if ratio <= 1:
            break
        n = int(np.ceil(n * ratio * 1.001))
    if n >= len(q) - 1 or ratio > 1:
        return old, old
    e.update(q=nq, xyz=nx, seconds=n * DT + 0.096)
    return old, p
