"""Fit turned stems from the side elevation. Keep video-specific tops and dimensions.
Source photo and landmarks documented in README.md. Only measured widths are stored.
"""

from sculpt import *
import json, sys
from scipy.ndimage import gaussian_filter1d

D = Path(__file__).parent
heights = dict(k=84, q=75, b=63, n=55, r=48, p=42.9)
radii = dict(k=17.5, q=17.5, b=15, n=15, r=15, p=13.35)


def trace(path):
    import cv2

    _, mask, stats, _ = cv2.connectedComponentsWithStats(
        np.uint8(cv2.imread(path).mean(2) > 75)
    )
    result = {}
    for i, (k, h) in enumerate(heights.items(), 1):
        x, y, w, l, _ = stats[i]
        assert w > 140 and l > 260
        rows = []
        for row in mask[y : y + l][::-1]:
            u = np.flatnonzero(row == i)
            rows.append([u[0], u[-1]])
        a = np.array(rows, float)
        base = a[: int(0.12 * l)]
        a = (a - base.mean()) * 2 * radii[k] / np.ptp(base)
        result[k] = np.round(gaussian_filter1d(a, 1.3, axis=0)[::2], 3).tolist()
    (D / "profiles.json").write_text(json.dumps(result))


if len(sys.argv) > 1:
    trace(sys.argv[1])
profiles = json.loads((D / "profiles.json").read_text())


def sides(k, z):
    a = np.array(profiles[k])
    return np.array(
        [np.interp(z, np.linspace(0, heights[k], len(a)), col) for col in a.T]
    )


def stem(k, cut, refcut, end):
    # Align the collars and the upper shoulder of the base. Keep the rounded
    # foot, the underside and the small features visible in the close-up.
    z = np.arange(0, cut, 0.16)
    u = np.interp(z, [0, cut], [0, refcut])
    left, right = sides(k, u)
    r = (right - left) / 2
    r = np.where(
        z < 1.6,
        radii[k] * (0.94 + 0.06 * np.sin(np.minimum(z / 1.6, 1) * np.pi / 2)),
        r,
    )
    t = np.clip((z - cut + 2) / 2, 0, 1)
    t = t * t * (3 - 2 * t)
    r = r * (1 - t) + end * t
    return lat([*zip(z, r), (cut + 0.08, end)])


def knight():
    # Fit the back and breast independently. Preserve thickness from the oblique video.
    a = stem("n", 20, 20, 11.55)
    rows = []
    for z in [19.7, 21, 23, 26, 29, 32, 35, 38, 39, 40, 41]:
        l, r = sides("n", z)
        b = np.interp(z, [19, 22, 29, 38, 41], [11.3, 10.7, 8.7, 6.1, 5.9])
        rows.append(
            (
                z,
                (l + r) / 2,
                (r - l) / 2,
                b,
                2.4,
                np.interp(z, [19, 23, 31, 39, 41], [0, 0.32, 0.4, 0.16, 0.06]),
            )
        )
    a += loft(
        rows
        + [(44, -4, 7.9, 6, 2.5, 0), (49, -5, 7, 5.8, 2.6, 0), (51, -5, 5, 4, 2, 0)]
    )
    # In the video the nose projects farther than on the catalogue piece.
    a += loft(
        [
            (-12, -48, 0.8, 2, 2, 0),
            (-11, -48, 4.4, 5.6, 3, 0),
            (-6, -47.6, 5.2, 6, 2.8, 0),
            (0, -46.5, 6.1, 5.6, 2.6, 0),
            (5, -47, 4.5, 4.6, 2.4, 0),
            (11, -47.1, 3.8, 4, 2.6, 0),
            (14, -47, 4.6, 4.6, 2.5, 0),
            (15.3, -47, 4.5, 4.6, 2.5, 0),
            (16.8, -47, 3.8, 3.7, 2.4, 0),
            (17.3, -47, 1.2, 1.7, 2, 0),
        ]
    ).rotate((0, 90, 0))
    for sign in [-1, 1]:
        a += box(-5.4, sign * 3.65, 52, 7, 2.9, 6)
        a += ball(0.5, sign * 5.25, 49.5, 1.55, 1.25, 1.55)
        a -= ball(16, sign * 3.8, 48, 1, 1, 1)
        a += M.batch_hull(
            [
                ball(-9, sign * 5.4, 49, 1.8, 1, 1.3),
                ball(-6, sign * 5.7, 47, 1, 0.85, 1),
            ]
        )
    for z in np.arange(22, 45, 1.48):
        a -= box(sides("n", z)[0] - 1, 0, z, 4, 18, 0.63)
    return a


dest = D / "regulation"
dest.mkdir(exist_ok=True)
for k, (cut, refcut, end) in dict(
    p=(24, 25, 5.23),
    r=(38, 39, 7.95),
    b=(31, 31, 6.1),
    q=(42, 45, 6.6),
    k=(42, 42, 6.6),
).items():
    a = stem(k, cut, refcut, end) + (make(k) ^ box(0, 0, cut + 50, 70, 70, 100))
    save(k, a, dest)
save("n", knight(), dest)
