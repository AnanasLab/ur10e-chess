"""Hand-fitted profiles in mm from IMG_1279. Nose points along X."""

import numpy as np, manifold3d as m, struct
from scipy.interpolate import PchipInterpolator
from pathlib import Path

M = m.Manifold
out = Path(__file__).parent / "assets"
out.mkdir(exist_ok=True)


def ball(x, y, z, a, b, c):
    return M.sphere(1, 48).scale((a, b, c)).translate((x, y, z))


def box(x, y, z, a, b, c):
    return M.cube((a, b, c), center=True).translate((x, y, z))


def lat(p):
    z, r = np.array(p).T
    t = np.unique(np.r_[z, np.arange(0, z[-1], 0.19)])
    return m.CrossSection(
        [[(0, 0), *zip(PchipInterpolator(z, r)(t), t), (0, z[-1])]]
    ).revolve(96)


def base(r, h=1):
    return [
        (z * h, r * f)
        for z, f in [
            (0, 0.92),
            (0.5, 0.976),
            (1.2, 0.995),
            (3, 1),
            (3.25, 0.975),
            (3.55, 0.996),
            (4.5, 0.995),
            (5.4, 0.969),
            (6.2, 0.91),
            (7, 0.795),
            (7.7, 0.716),
            (8.6, 0.68),
            (10.2, 0.68),
            (11, 0.655),
            (11.6, 0.593),
            (12.3, 0.55),
        ]
    ]


def loft(rows):
    z, *cols = np.array(rows).T
    t = np.linspace(z[0], z[-1], 100)
    x, a, b, p, groove = PchipInterpolator(z, np.array(cols).T)(t).T
    u = np.arange(128) * 2 * np.pi / 128

    def power(v):
        return np.sign(v) * abs(v) ** (2 / p[:, None])

    X = power(np.cos(u))
    Y = power(np.sin(u))
    # two shallow channels along the flanks, leaving a raised forechest
    Y *= 1 - groove[:, None] * np.exp(-(((X - 0.35) / 0.24) ** 2))
    X = x[:, None] + a[:, None] * X
    Y = b[:, None] * Y
    V = np.stack([X, Y, np.broadcast_to(t[:, None], X.shape)], 2).reshape(-1, 3)
    T = []
    for i in range(len(V) - 128):
        j = i + 1 if i % 128 != 127 else i - 127
        T.extend([(i, j, j + 128), (i, j + 128, i + 128)])
    for i in range(1, 127):
        T.extend([(0, i + 1, i), (-128, len(V) - 128 + i, len(V) - 127 + i)])
    return M(m.Mesh(V.astype("f"), (np.array(T) % len(V)).astype("uint32")))


def horse():
    a = lat(base(15) + [(14, 7.9), (16, 8.5), (18, 11.4), (19.5, 12), (21, 11.6)])
    a += loft(
        [
            (18, 0, 10, 10, 2, 0),
            (21, 0, 12, 10.6, 2, 0.07),
            (25, 0.1, 12, 9.1, 2.1, 0.34),
            (31, -1, 9.7, 7.7, 2.2, 0.39),
            (37, -3.3, 7.1, 6.6, 2.2, 0.27),
            (43, -4.7, 6.7, 5.9, 2.4, 0.08),
            (49, -5, 6.6, 5.6, 2.6, 0),
            (51, -5, 5, 4, 2, 0),
        ]
    )
    # muzzle loft, local z becomes x and local x becomes minus z
    a += loft(
        [
            (-11.8, -48, 0.9, 2, 2, 0),
            (-10, -48, 4.8, 5.7, 3, 0),
            (-5, -47.6, 5.3, 6, 2.8, 0),
            (0, -47, 5.7, 5.6, 2.6, 0),
            (5, -46.3, 4.5, 4.6, 2.4, 0),
            (12, -45.5, 4.1, 4, 2.6, 0),
            (14, -45.7, 4.8, 4.6, 2.5, 0),
            (15.3, -45.7, 4.7, 4.6, 2.5, 0),
            (17, -45.7, 3.8, 3.7, 2.4, 0),
            (17.65, -45.7, 1.2, 1.7, 2, 0),
        ]
    ).rotate((0, 90, 0))
    for s in [-1, 1]:
        a += box(-5, s * 3.65, 52, 7, 2.9, 6)
        a += ball(0.5, s * 5.25, 49.5, 1.55, 1.25, 1.55)
        a -= ball(16, s * 3.8, 47, 1, 1, 1)
    for z in np.arange(23, 47, 1.55):
        a -= box(
            np.interp(z, [23, 31, 37, 43, 47], [-12, -10.7, -10.4, -11.4, -11.5]) - 1,
            0,
            z,
            3.8,
            19,
            0.54,
        )
    return a


def make(k):
    if k == "n":
        return horse()
    if k == "p":
        return lat(
            base(13.35, 0.93)
            + [
                (14, 6.3),
                (18, 5.55),
                (23, 5.23),
                (24.5, 5.4),
                (25.7, 6.65),
                (26.5, 7.15),
                (27.5, 7.15),
                (28.4, 6.4),
                (28.9, 4.1),
            ]
        ) + ball(0, 0, 35, 8.35, 8.35, 7.9)
    if k == "r":
        a = lat(
            base(15, 1.17)
            + [
                (17, 9.1),
                (22, 8.2),
                (32, 7.7),
                (38, 7.95),
                (39.6, 8.5),
                (40.6, 10.8),
                (41.5, 11.3),
                (47.6, 11.3),
                (48, 11),
            ]
        )
        a -= M.cylinder(9, 8.9, 8.9, 96).translate((0, 0, 42.9))
        for t in (0, 90):
            a -= box(0, 0, 47, 26, 2.45, 7.6).rotate((0, 0, t))
        return a.rotate((0, 0, 45))
    if k == "b":
        a = lat(
            base(15, 1.14)
            + [
                (18, 6.5),
                (26, 5.95),
                (31, 6.1),
                (32, 7),
                (33, 10.3),
                (34, 11.5),
                (35, 11.6),
                (36, 10.8),
                (36.7, 8.3),
                (37.4, 7.85),
                (39, 7.8),
                (40, 7.15),
                (41, 7.85),
                (42, 8.1),
                (43, 7.95),
                (45, 9.1),
                (48, 9.95),
                (50, 9.9),
                (53, 9),
                (56, 6.65),
                (58, 3.8),
            ]
        ) + ball(0, 0, 59, 4.25, 4.25, 4)
        return a - box(5.2, 0, 0, 25, 28, 2.15).rotate((0, -31, 0)).translate(
            (0, 0, 51)
        )
    a = lat(
        base(17.5, 1.41)
        + [
            (21, 8.3),
            (29, 7),
            (38, 6.45),
            (42, 6.6),
            (43, 7.6),
            (44, 11.6),
            (45, 13.4),
            (46, 13.6),
            (47, 12.7),
            (48.6, 10.2),
            (49, 9.8),
            (50, 8),
            (51, 7.5),
            (52, 8.6),
            (53, 9.1),
            (54, 8.6),
            (55, 8.4),
            (56, 9),
        ]
    )
    if k == "k":
        # conical crown with a short plinth below the cross
        a += m.CrossSection(
            [
                [
                    (0, 55),
                    (8.5, 55),
                    (13.2, 69),
                    (13.2, 70),
                    (7.5, 70),
                    (7.5, 71.8),
                    (0, 71.8),
                ]
            ]
        ).revolve(96)
        return a + box(0, 0, 77.5, 4.9, 4.7, 13) + box(0, 0, 79, 13, 4.7, 4.9)
    a += m.CrossSection(
        [
            [
                (0, 55),
                (8.5, 55),
                (9.9, 60),
                (12.6, 64),
                (13.3, 66),
                (13, 67),
                (10.6, 67),
                (9.4, 65),
                (6, 64),
                (0, 64),
            ]
        ]
    ).revolve(96)
    for t in np.arange(0, 360, 36):
        a -= ball(12, 0, 69, 4.3, 2.7, 3.15).rotate((0, 0, t))
    return (
        a
        + M.cylinder(10, 4, 2.2, 48).translate((0, 0, 63))
        + ball(0, 0, 72, 2.9, 2.9, 3)
    )


def save(k, a, out):
    a = a.simplify(0.025)
    assert a.volume() > 0 and len(a.decompose()) == 1, (
        k,
        a.status(),
        len(a.decompose()),
    )
    g = a.to_mesh()
    v = g.vert_properties[g.tri_verts] * 0.001
    print(k, a.bounding_box(), len(v), flush=True)
    with (out / (k + ".stl")).open("wb") as f:
        f.write(bytes(80) + struct.pack("<I", len(v)))
        for tri in v:
            f.write(struct.pack("<12fH", 0, 0, 0, *tri.ravel(), 0))


if __name__ == "__main__":
    for k in "pnbrqk":
        save(k, make(k), out)
