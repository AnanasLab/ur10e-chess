"""Fit projected rim, collar and crown contours in rectified RGB. No position prior."""

import json
from functools import lru_cache
import numpy as np, cv2
import assets as a, vision as v

L = json.loads((v.HERE / "layout.json").read_text())
E = (np.linalg.inv(L["board"]) @ np.asarray(L["camera"]["T"]))[:3, 3] * 1000
S = np.array([64, -64]) / (a.PITCH * 1000)
t = np.arange(48) * np.pi / 24
unit = np.c_[np.cos(t), np.sin(t)]


def circles(k):
    return {
        "p": [(35.5, 7.45)],
        "r": [(46, 11.6), (47, 7.8)],
        "n": [(18, 11.8)],
        "b": [(35, 11), (47, 9.7), (60, 3.3)],
        "q": [(43, 12), (70, 13), (74, 4)],
        "k": [(48, 12), (69, 12), (71, 6)],
    }[k]


def template(i, k, yaw, eye=tuple(E)):
    center = v.XY[i] * a.PITCH * 1000
    im = np.zeros((120, 120), np.float32)

    def proj(z, points):
        p = (points + (center - eye[:2]) * z / eye[2]) / (1 - z / eye[2])
        return np.int32(np.round((60 + p * S) * 16))

    def fill(poly, c):
        cv2.fillPoly(im, [poly], float(c), shift=4)

    rot = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    fill(proj(3, unit * a.BASE[k] * 500), 1)
    for j, (z, r) in enumerate(circles(k)):
        fill(proj(z, unit * r), 2 + j)
    if k == "n":
        hull = np.concatenate(
            [
                proj(z, (unit * [rx, ry] + [x, 0]) @ rot)
                for z, x, rx, ry in [(49, -6, 5.5, 5.6), (44, 11, 4.1, 4.1)]
            ]
        )
        fill(cv2.convexHull(hull), 3)
    if k == "k":
        fill(proj(81, np.array([[-7, -2], [7, -2], [7, 2], [-7, 2]]) @ rot), 5)
    return tensor(im, 0.15, 1.0)


def tensor(im, floor, sigma):
    g = cv2.GaussianBlur(im.astype("f"), (7, 7), sigma)
    x = cv2.Sobel(g, -1, 1, 0) / 8
    y = cv2.Sobel(g, -1, 0, 1) / 8
    q = x * x + y * y
    mag = q / (q + floor**2)
    return np.stack(
        (mag * 0.54, (x * x - y * y) / (q + floor**2), 2 * x * y / (q + floor**2)),
        axis=-1,
    )


@lru_cache(maxsize=64)
def bank(i, eye=tuple(E)):
    out = []
    for k in "prbqkn":
        for yaw in (
            np.arange(24) * np.pi / 12
            if k == "n"
            else [0, np.pi / 2]
            if k == "k"
            else [0]
        ):
            t = template(i, k, yaw, eye)
            y, x = np.nonzero(t[:, :, 0] > 0.006)
            x0, x1, y0, y1 = x.min(), x.max() + 1, y.min(), y.max() + 1
            q = t[y0:y1, x0:x1].copy()
            out.append((k, yaw, q / q[:, :, 0].sum() ** 0.82 / 3.0, x0, x1, y0, y1))
    return out


def fit(chip, i, eye=tuple(E)):
    # Reuse identical pixels when comparing one and two views of the same frame.
    return _fit(np.ascontiguousarray(chip, dtype=np.uint8).tobytes(), int(i), eye)


@lru_cache(maxsize=128)
def _fit(pixels, i, eye):
    chip = np.frombuffer(pixels, dtype=np.uint8).reshape(96, 96, 3)
    g = cv2.cvtColor(chip, cv2.COLOR_RGB2GRAY).astype("f")
    t = tensor(g, 2.3, 1.15)
    # Downweight the straight checkerboard boundaries but keep the projected heads.
    for j in (16, 80):
        t[j - 2 : j + 3] *= 0.22
        t[:, j - 2 : j + 3] *= 0.22
    t = np.pad(t, ((29, 29), (29, 29), (0, 0)))
    best = {}
    trials = {}
    for k, yaw, q, x0, x1, y0, y1 in bank(i, eye):
        # +/- 15 pixels around the nominal cell centre.
        r = cv2.matchTemplate(t[y0 + 2 : y1 + 32, x0 + 2 : x1 + 32], q, cv2.TM_CCORR)
        _, score, _, (x, y) = cv2.minMaxLoc(r)
        trials[k] = trials.get(k, 0) + 1
        if k not in best or score > best[k][0]:
            best[k] = (score, x - 15, y - 15, yaw)
    # Presence and pose use the strongest contour. For class comparison,
    # account for the number of orientations searched. A fixed per-class
    # adjustment preserves the ranking of different squares for that piece.
    presence = max(row[0] for row in best.values())
    score_scale = .03
    for k, count in trials.items():
        peak, x, y, yaw = best[k]
        best[k] = (float(peak - score_scale * np.log(count)), x, y, yaw)
    return presence, best


def contour(k, yaw, project):
    # Groups are opaque, nearer heads cover collars. Convex extrusion by height band.
    layers = [[(1, a.BASE[k] * 500), (6, a.BASE[k] * 500), (10, a.BASE[k] * 360)]]
    z = {"p": 28, "n": 18, "b": 35, "r": 38, "q": 43, "k": 48}[k]
    layers += [[(8, 10), (15, 8), (z - 3, 6), (z, 7)]]
    layers += {
        "p": [[(30, 5), (33, 7), (36, 7.4), (40, 6), (43, 0.2)]],
        "r": [[(37, 10), (42, 11.5), (48, 11.5)], [(47, 8)]],
        "b": [[(34, 11), (37, 10)], [(39, 7), (46, 10), (51, 9), (58, 3)], [(60, 3)]],
        "q": [[(42, 12), (45, 11)], [(47, 7), (70, 13)], [(70, 7)], [(74, 3.5)]],
        "k": [[(47, 12), (50, 11)], [(53, 7), (69, 12)], [(71, 6)]],
        "n": [[(18, 12), (20, 11)]],
    }[k]
    rot = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    shapes = [
        np.concatenate([np.c_[unit * r, np.full(48, z)] for z, r in l]) for l in layers
    ]
    if k == "n":
        for rings in [
            [(19, 0, 10, 8), (26, 3, 8, 6), (49, -6, 5, 5)],
            [(53, -6, 5, 5), (44, 11, 4, 4), (43, -4, 5, 5), (49, 10, 3, 3)],
        ]:
            shapes.append(
                np.concatenate(
                    [
                        np.c_[(unit * [rx, ry] + [x, 0]) @ rot, np.full(48, z)]
                        for z, x, rx, ry in rings
                    ]
                )
            )
    if k == "k":
        for w, h, l in [(2.5, 72, 84), (7, 75, 80)]:
            shapes.append(
                np.array(
                    [
                        np.r_[np.array([x, y]) @ rot, z]
                        for x in [-w, w]
                        for y in [-2, 2]
                        for z in [h, l]
                    ]
                )
            )
    return [project(p) for p in shapes]


def side(cam, img):
    T = np.linalg.inv(cam["T"]) @ L["board"]
    K = np.array(cam["K"])
    D = np.array(cam["D"])

    def proj(p):
        return cv2.projectPoints(
            p * 0.001, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, D
        )[0][:, 0]

    t = tensor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 2.3, 1.05)

    def score(i, k, x, y, yaw):
        origin = v.XY[i] * a.PITCH * 1000 + [x / S[0], y / S[1]]
        shapes = contour(k, yaw, lambda p: proj(p + np.r_[origin, 0]))
        x0, y0 = np.int32(np.floor(np.min(np.concatenate(shapes), axis=0))) - 5
        x1, y1 = np.int32(np.ceil(np.max(np.concatenate(shapes), axis=0))) + 5
        mask = np.zeros((y1 - y0, x1 - x0), np.float32)
        for j, q in enumerate(shapes):
            cv2.fillConvexPoly(
                mask,
                cv2.convexHull(np.int32(np.round((q - [x0, y0]) * 16))),
                float(j + 1),
                shift=4,
            )
        g = tensor(mask, 0.17, 0.9)
        w = np.linspace(1, 0.05, g.shape[0])[:, None, None].astype("f") ** 2
        g *= w
        r = cv2.matchTemplate(t[y0 - 3 : y1 + 3, x0 - 3 : x1 + 3], g, cv2.TM_CCORR)
        return r.max() / g[:, :, 0].sum() ** 0.88 / 2.1

    return score


KIT = "ppppppppnnrrbbqk"


def assign(candidates, inventory):
    """Match to physical copies. Missing pieces need not be present. Pawns cannot remain on either promotion rank."""
    from scipy.optimize import linear_sum_assignment

    if inventory is None:
        for i, row in candidates.items():
            ranked = sorted(row, key=row.get, reverse=True)
            yield i, ranked[0], row[ranked[0]][0] - row[ranked[1]][0]
        return
    for white in (True, False):
        ids = [i for i, row in candidates.items() if next(iter(row)).isupper() == white]
        pool = [k for k in inventory if k.isupper() == white]
        if not ids:
            continue
        if len(ids) > len(pool):
            raise ValueError(
                "More occupied squares than available pieces of one colour"
            )
        cost = np.array([[-candidates[i][k][0] for k in pool] for i in ids])
        for row, i in enumerate(ids):
            if v.NAMES[i][1] in "18":
                cost[row, [k.lower() == "p" for k in pool]] = np.inf
        rows, cols = linear_sum_assignment(cost)
        best = cost[rows, cols].sum()
        for row, col in zip(rows, cols):
            alternative = cost.copy()
            alternative[row, np.array(pool) == pool[col]] = 1e6
            r, c = linear_sum_assignment(alternative)
            yield ids[row], pool[col], float(alternative[r, c].sum() - best)


def refine(
    chips,
    result,
    shoulder=None,
    distorted=False,
    camera=None,
    network_weight=0.20,
    inventory=KIT + KIT.upper(),
    side_weight=0.65,
    alternatives=None,
    eye=tuple(E),
):
    """Fit rectified RGB, optionally using an oblique RGB and a known physical kit.

    result is a vision.detect_yolo output, or {} for geometry alone. Set inventory=None
    for unknown material. Camera T is optical-to-world in the observation pose.
    Confidence is based on the assignment margin, not calibrated probability.
    """
    aux = None
    if shoulder is not None:
        camera = dict(camera or json.loads((v.HERE / "refine_camera.json").read_text()))
        if tuple(camera["size"]) != shoulder.shape[1::-1]:
            raise ValueError("Provide shoulder calibration at the input resolution")
        if not distorted:
            camera["D"] = [0.0] * 5
        aux = side(camera, shoulder)
    priors = result.get("pieces", {})
    candidates = {}
    for i, chip in enumerate(chips):
        presence, scores = fit(chip, i, eye)
        # Dark pieces lose edge contrast in shadow. Verify a YOLO detection
        # against the same projected shapes after lifting the shadows.
        if presence < 0.86 and v.NAMES[i] in priors:
            lifted = np.sqrt(chip.astype(np.float32) * 255).astype(np.uint8)
            presence, scores = fit(lifted, i, eye)
        if presence < 0.86:
            continue
        white = chip[38:58, 38:58].mean() > 116
        row = {}
        for k, (base, x, y, yaw) in scores.items():
            angles = (
                [yaw, yaw + np.pi]
                if k == "n"
                else [0, np.pi / 2]
                if k == "k"
                else [yaw]
            )

            side_score, theta = max(
                ((side_weight * aux(i, k, x, y, t) if aux else 0.0), t)
                for t in (angles if aux else [yaw])
            )
            row[k.upper() if white else k] = (base + side_score, x, y, theta)
        candidates[i] = row
    # Measure per-colour agreement before assignment. On a domain shift,
    # confident but systematic class errors can otherwise dominate close fits.
    reliability = {}
    for white in (True, False):
        geometric = {
            (v.NAMES[i], max(row, key=row.get))
            for i, row in candidates.items()
            if next(iter(row)).isupper() == white
        }
        neural = {
            (key, p["symbol"])
            for key, p in priors.items()
            if p["symbol"].isupper() == white
        }
        agreement = 2 * len(geometric & neural) / max(1, len(geometric) + len(neural))
        reliability[white] = agreement**2 if network_weight > 0 else 0.0
    for i, row in candidates.items():
        prior = priors.get(v.NAMES[i])
        if prior and prior["symbol"] in row:
            k = prior["symbol"]
            score, x, y, yaw = row[k]
            row[k] = (
                score + network_weight * reliability[k.isupper()] * prior["confidence"],
                x,
                y,
                yaw,
            )
    out = {}
    if alternatives is not None:
        for i, row in candidates.items():
            alternatives[v.NAMES[i]] = {}
            for sym, (_, dx, dy, angle) in row.items():
                pt = v.XY[i] * a.PITCH + np.array([dx, dy]) / S * 0.001
                alternatives[v.NAMES[i]][sym] = dict(
                    symbol=sym,
                    x=float(pt[0]),
                    y=float(pt[1]),
                    yaw=float(angle) if sym.lower() == "n" else 0.0,
                    diameter=float(a.BASE[sym.lower()]),
                )
    for i, symbol, margin in assign(candidates, inventory):
        _, x, y, yaw = candidates[i][symbol]
        xy = v.XY[i] * a.PITCH + [x / S[0] * 0.001, y / S[1] * 0.001]
        prior = priors.get(v.NAMES[i])
        if prior and prior["symbol"] == symbol and reliability[symbol.isupper()] > 0.25:
            # Regression is subpixel on matching synthetic domains. The long
            # axis is easier to recover from the outline than its direction.
            xy = np.array([prior["x"], prior["y"]])
            if symbol.lower() == "n" and np.cos(yaw - prior["yaw"]) < 0:
                yaw += np.pi
        out[v.NAMES[i]] = dict(
            symbol=symbol,
            x=float(xy[0]),
            y=float(xy[1]),
            yaw=float(np.angle(np.exp(1j * yaw))) if symbol.lower() == "n" else 0.0,
            confidence=float(1 - np.exp(-4 * margin)),
            diameter=float(a.BASE[symbol.lower()]),
            margin=float(margin),
        )
    return dict(
        result,
        pieces=out,
        network_reliability={"white": reliability[True], "black": reliability[False]},
    )
