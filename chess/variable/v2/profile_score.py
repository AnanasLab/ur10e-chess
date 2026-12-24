"""Outer width overlap against the catalogue after normalizing height and base.
The reference contributed to the fit. This measures fidelity to that image only.
"""

import numpy as np, json
from pathlib import Path

D = Path(__file__).parent
profiles = json.loads((D / "profiles.json").read_text())


def score(path, k):
    v = np.fromfile(path, offset=84, dtype="(4,3)f4,u2")["f0"][:, 1:].astype(float)
    a = np.array(profiles[k])
    a -= a[: int(0.12 * len(a))].mean()
    v[:, :, 2] /= v[:, :, 2].max()
    base = v[v[:, :, 2] < 0.12, 0]
    v[:, :, 0] = (
        (v[:, :, 0] - (base.max() + base.min()) / 2)
        * np.ptp(a[: int(0.12 * len(a))])
        / np.ptp(base)
    )
    left = v.reshape(-1, 3)
    right = np.roll(v, -1, axis=1).reshape(-1, 3)
    pred = []
    for z in np.linspace(0.001, 0.999, len(a)):
        sel = (left[:, 2] < z) != (right[:, 2] < z)
        p = left[sel]
        d = right[sel] - p
        x = p[:, 0] + (z - p[:, 2]) * d[:, 0] / d[:, 2]
        pred.append([x.min(), x.max()])
    b = np.array(pred)
    # Correct the small sideways camera tilt on turned figures.
    if k != "n":
        a -= a.mean(1, keepdims=True)
        b -= b.mean(1, keepdims=True)
    lo = np.maximum(a[:, 0], b[:, 0])
    hi = np.minimum(a[:, 1], b[:, 1])
    inter = np.maximum(0, hi - lo).sum()
    return round(
        float(inter / (np.ptp(a, axis=1).sum() + np.ptp(b, axis=1).sum() - inter)), 4
    )


result = {
    name: {k: score(folder / (k + ".stl"), k) for k in "pnbrqk"}
    for name, folder in [
        ("original", D.parents[1] / "assets"),
        ("video", D / "assets"),
        ("regulation", D / "regulation"),
    ]
}
print(json.dumps(result, indent=2))
