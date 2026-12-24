"""Measure the surfaces directly from exported triangles, in mm."""

import numpy as np, json
from pathlib import Path
import manifold3d as m

D = Path(__file__).parent / "leap"


def triangles(name):
    return (
        np.fromfile(D / (name + ".stl"), offset=84, dtype="(4,3)f4,u2")["f0"][
            :, 1:
        ].astype(float)
        * 1000
    )


def solid(t):
    v, i = np.unique(t.reshape(-1, 3), axis=0, return_inverse=True)
    a = m.Manifold(m.Mesh(v.astype("f"), i.reshape(-1, 3).astype("uint32")))
    assert a.volume() > 0 and a.status() == m.Error.NoError
    return a


def top(t, x, y):
    a, b, c = t.transpose(1, 0, 2)
    u = b - a
    v = c - a
    mat = np.stack([u[:, :2], v[:, :2]], axis=2)
    ok = abs(np.linalg.det(mat)) > 1e-10
    q = np.linalg.solve(mat[ok], ([x, y] - a[ok, :2])[..., None])[:, :, 0]
    hit = (q.min(1) >= -1e-6) & (q.sum(1) <= 1.000001)
    return float((a[ok, 2] + q[:, 0] * u[ok, 2] + q[:, 1] * v[ok, 2])[hit].max())


lid = triangles("lid")
case = solid(lid) + solid(triangles("housing"))
p = triangles("paddle")
cap = solid(p)
report = {}
for angle in np.linspace(-0.0751, 0.0751, 41):
    a = cap.rotate((0, np.degrees(angle), 0)).translate((0, 24, 39.91))
    assert (a ^ case).volume() < 1e-6, angle
    if abs(angle) < 0.07509:
        continue
    t = a.to_mesh()
    tri = t.vert_properties[t.tri_verts].astype(float)
    s = np.sign(angle)
    low = top(tri, s * 44, 24)
    high = top(tri, -s * 44, 24)
    rim = top(lid, s * 49, 24)
    report["right" if s > 0 else "left"] = dict(
        low=low, high=high, rim=rim, step=low - rim
    )
    assert abs(low - rim) < 0.025 and 6 < high - low < 7
print(json.dumps(dict(poses=41, mm=report), indent=2))
