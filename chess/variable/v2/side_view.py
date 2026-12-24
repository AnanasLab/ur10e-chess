"""Use the calibrated shoulder view to distinguish pieces with similar top views."""

from predict import *
from refine import tensor
from scipy.spatial import ConvexHull
from scipy.special import logsumexp


@lru_cache(None)
def layers(k):
    v = (
        np.fromfile(HERE / "regulation" / (k + ".stl"), offset=84, dtype="(4,3)f4,u2")[
            "f0"
        ][:, 1:]
        .reshape(-1, 3)
        .astype(float)
    )
    cuts = dict(
        p=[0, 12, 25, 29, 44],
        n=[0, 18, 40, 56],
        b=[0, 15, 32, 38, 57, 64],
        r=[0, 17, 40, 49],
        q=[0, 18, 43, 51, 67, 76],
        k=[0, 18, 43, 51, 70, 72, 85],
    )[k]
    parts = []
    for a, b in zip(cuts, cuts[1:]):
        p = v[(v[:, 2] >= a * 0.001 - 0.00035) & (v[:, 2] <= b * 0.001 + 0.00035)]
        p = np.unique(np.round(p, 4), axis=0)
        parts.append(p[ConvexHull(p).vertices])
    return parts


def evidence(im, B, z):
    cam = cams["shoulder_down"]
    t = tensor(cv.cvtColor(im, cv.COLOR_RGB2GRAY), 2.3, 1.05)
    out = np.zeros((64, 6))

    def score(k, T):
        parts = layers(k)
        uv = project(cam, apply(T, np.concatenate(parts)))
        x, y = np.floor(uv.min(0)).astype(int) - 5
        X, Y = np.ceil(uv.max(0)).astype(int) + 5
        if min(x, y) < 4 or X + 4 >= im.shape[1] or Y + 4 >= im.shape[0]:
            return None
        mask = np.zeros((Y - y, X - x), "f")
        for j, q in enumerate(np.split(uv, np.cumsum(list(map(len, parts)))[:-1])):
            cv.fillConvexPoly(
                mask,
                cv.convexHull(np.int32(np.rint((q - [x, y]) * 16))),
                float(j + 1),
                shift=4,
            )
        g = tensor(mask, 0.17, 0.9)
        g *= np.linspace(1, 0.05, len(g), dtype="f")[:, None, None] ** 2
        r = cv.matchTemplate(t[y - 3 : Y + 3, x - 3 : X + 3], g, cv.TM_CCORR)
        return float(r.max() / g[:, :, 0].sum() ** 0.88 / 2.1)

    for i, row in enumerate(z):
        if row[0] >= max(row[1:13]):
            continue
        xy = XY[i] + 0.005 * row[13:15]
        a = np.arctan2(row[16], row[15])
        scores = []
        for k in "pnbrqk":
            angles = {
                "n": [a, a + np.pi],
                "k": [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            }.get(k, [0])
            vals = [score(k, B @ pose(*xy, 0, theta)) for theta in angles]
            scores.append(None if None in vals else max(vals))
        if None not in scores:
            out[i] = scores
    return out


def combine(z, e, weight):
    # Preserve probability of occupancy and colour. Only redistribute type evidence.
    out = z.copy()
    for start in [1, 7]:
        v = z[:, start : start + 6]
        u = v + weight * e
        out[:, start : start + 6] = (
            u + logsumexp(v, 1, keepdims=True) - logsumexp(u, 1, keepdims=True)
        )
    return out
