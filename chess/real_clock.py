"""Measure the physical clock rocker in two calibrated RGB views."""

import cv2 as cv
import numpy as np


def seed(image, cam, plane):
    """Locate the rocker anywhere in the wrist view. Only table height/normal are known."""
    K, D, T = (np.array(cam[k], float) for k in ("K", "D", "T"))
    n, origin = plane[:3, 2], plane[:3, 3]
    eye = T[:3, 3]
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    candidates = []
    for level in (142, 110, 178, 205, 85):
        for c in cv.findContours(
            cv.threshold(gray, level, 255, cv.THRESH_BINARY)[1],
            cv.RETR_LIST,
            cv.CHAIN_APPROX_SIMPLE,
        )[0]:
            if cv.contourArea(c) < 280:
                continue
            uv = cv.approxPolyDP(c, 0.035 * cv.arcLength(c, True), True)[:, 0]
            if len(uv) != 4:
                continue
            xy = cv.undistortPoints(np.float64(uv), K, D)[:, 0]
            rays = np.c_[xy, np.ones(4)] @ T[:3, :3].T
            p = eye + rays * (((origin - eye) @ n + 0.048) / (rays @ n))[:, None]
            lengths = np.linalg.norm(p - np.roll(p, 1, 0), axis=1)
            err = np.linalg.norm(np.sort(lengths) - [0.028, 0.028, 0.092, 0.092])
            if err > 0.023:
                continue
            x = (p - np.roll(p, 1, 0))[lengths.argmax()]
            x /= np.linalg.norm(x)
            for sign in (-1, 1):
                X = sign * x
                Y = np.cross(n, X)
                # Burgundy housing extends farther towards the display (-Y).
                samples = np.array(
                    [
                        [u, v]
                        for v in (-0.037, 0.045, -0.019, 0.019, 0.0)
                        for u in np.linspace(-0.051, 0.051, 23)
                    ]
                )
                w = p.mean(0) + samples[:, 0, None] * X + samples[:, 1, None] * Y
                t = np.linalg.inv(T)
                pix = cv.projectPoints(w, cv.Rodrigues(t[:3, :3])[0], t[:3, 3], K, D)[0]
                rgb = (
                    cv.remap(image, np.float32(pix), None, cv.INTER_LINEAR)
                    .reshape(5, -1, 3)
                    .astype(float)
                )
                red = np.median(rgb[:, :, 0] - rgb[:, :, 2], axis=1)
                light = np.median(rgb.mean(2), axis=1)
                contrast = light[4] - max(light[2:4])
                score = contrast + 0.45 * (red[0] - red[1]) - 1500 * err
                if contrast > 0:
                    C = np.eye(4)
                    C[:3, :3] = np.c_[X, Y, n]
                    C[:3, 3] = p.mean(0) - C[:3, :3] @ [0, 0.024, 0.048]
                    candidates.append((score, C, level))
    if not candidates:
        raise ValueError("Не вижу клавишу часов")
    return sorted(candidates, key=lambda item: -item[0])


def rays(image, cam, clock, level=142):
    K, D = np.array(cam["K"]), np.array(cam["D"])
    T = np.array(cam["T"])
    t = np.linalg.inv(T) @ clock
    model = np.array(
        [
            [0.046, 0.038, 0.048],
            [0.046, 0.010, 0.048],
            [-0.046, 0.010, 0.048],
            [-0.046, 0.038, 0.048],
        ]
    )
    uv = cv.projectPoints(model, cv.Rodrigues(t[:3, :3])[0], t[:3, 3], K, D)[0][:, 0]
    roi = cv.convexHull(np.float32(uv.mean(0) + 1.85 * (uv - uv.mean(0))))
    mask = np.zeros(image.shape[:2], np.uint8)
    cv.fillConvexPoly(mask, roi.astype("int32"), 255)
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    contours = cv.findContours(
        (mask & ((gray > level) * 255).astype("uint8")),
        cv.RETR_EXTERNAL,
        cv.CHAIN_APPROX_NONE,
    )[0]
    c = max(contours, key=cv.contourArea)
    if not 0.6 < cv.contourArea(c) / cv.contourArea(np.float32(uv)) < 1.35:
        raise ValueError("rocker area")
    p = c[:, 0].astype(float)
    poly = cv.approxPolyDP(c, 0.035 * cv.arcLength(c, True), True)[:, 0]
    if len(poly) != 4:
        raise ValueError("rocker contour")
    poly = min(
        (np.roll(q, i, 0) for q in (poly, poly[::-1]) for i in range(4)),
        key=lambda q: np.linalg.norm(q - uv),
    )
    lines = []
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        v = (b - a).astype(float)
        v /= np.linalg.norm(v)
        normal = np.array([-v[1], v[0]])
        f = (p - a) @ v / np.linalg.norm(b - a)
        edge = p[(f > 0.15) & (f < 0.85) & (abs((p - a) @ normal) < 6)]
        if len(edge) < 6:
            raise ValueError("edge missing")
        x, y, u, w = cv.fitLine(np.float32(edge), cv.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append([-y, x, y * u - x * w])
    corners = np.cross(np.roll(lines, 1, 0), lines)
    px = corners[:, :2] / corners[:, 2:]
    xy = cv.undistortPoints(np.float64(px), K, D)[:, 0]
    return T[:3, 3], np.c_[xy, np.ones(4)] @ T[:3, :3].T


def measure(wrist, shoulder, cameras, clock):
    candidates = []
    for _, C, level in seed(wrist, cameras["wrist"], np.asarray(clock)):
        try:
            a, u = rays(wrist, cameras["wrist"], C, level)
        except (ValueError, cv.error):
            continue
        for threshold in dict.fromkeys((142, level, 110, 178, 85, 205)):
            try:
                b, v = rays(shoulder, cameras["shoulder_down"], C, threshold)
                result = triangulate(a, u, b, v, C)
                if result["pressed"] != "unknown":
                    return result
                if result["valid_geometry"]:
                    candidates.append(result)
            except (ValueError, cv.error, np.linalg.LinAlgError):
                continue
    return consensus(candidates)


def consensus(candidates):
    # Different brightness thresholds see different parts of the white bevel.
    # Align the endpoint order before comparing slopes within this frame pair.
    if not candidates:
        return dict(pressed="unknown")
    ref = candidates[0]
    axis = near_pad(ref)
    aligned = []
    for m in candidates:
        if near_pad(m) != axis:
            points = np.roll(m["corners_world"], 2, axis=0)
            m = dict(m, corners_world=points.tolist(),
                     edge_delta_mm=(-np.asarray(m["edge_delta_mm"])[::-1]).tolist(),
                     left_mm=m["right_mm"], right_mm=m["left_mm"])
        aligned.append(m)
    slopes, indices = np.unique(
        [m["edge_delta_mm"] for m in aligned], axis=0, return_index=True
    )
    if len(slopes) < 2:
        return dict(pressed="unknown")
    ends = np.median(slopes, axis=0)
    tilt = float(ends.mean())
    spread = float(np.median(np.abs(slopes - tilt)))
    # Both long edges must agree. Reject level and poorly resolved rockers.
    if ends[0] * ends[1] <= 0 or abs(tilt) <= max(spread, 1.0):
        return dict(pressed="unknown")
    i = int(np.argmin(np.linalg.norm(slopes - ends, axis=1)))
    return dict(aligned[indices[i]], pressed="left" if tilt > 0 else "right",
                tilt_mm=tilt, spread_mm=spread)


def triangulate(a, u, b, v, clock):
    points = []
    res = []
    for x, y in zip(u, v):
        i, j = np.linalg.lstsq(np.c_[x, -y], b - a, rcond=None)[0]
        p = a + i * x
        q = b + j * y
        points.append((p + q) / 2)
        res.append(float(np.linalg.norm(p - q) * 1000))
    h = 1000 * (np.array(points) - clock[:3, 3]) @ clock[:3, 2]
    lengths = np.linalg.norm(np.diff(np.array(points + points[:1]), axis=0), axis=1)
    if np.max(abs(lengths - [0.028, 0.092, 0.028, 0.092])) > 0.009:
        raise ValueError("rocker dimensions")
    dz = h[:2] - h[[3, 2]]
    side = "unknown"
    valid = bool(max(res) < 4 and np.all((h > 36) & (h < 61)))
    if valid:
        if min(dz) > 3:
            side = "left"
        if max(dz) < -3:
            side = "right"
    return dict(
        pressed=side,
        valid_geometry=valid,
        edge_delta_mm=dz.tolist(),
        right_mm=float(h[:2].mean()),
        left_mm=float(h[2:].mean()),
        max_ray_gap_mm=max(res),
        corners_world=np.array(points).tolist(),
    )


def pad_target(measurement, clock_frame, side):
    """Use measured midpoint height and the housing axis, independent of tilt."""
    if side not in ("left", "right"):
        raise ValueError("Unknown clock button")
    midpoint = np.mean(measurement["corners_world"], axis=0)
    return midpoint + (-0.028 if side == "left" else 0.028) * np.asarray(clock_frame)[:3, 0]


def raised_target(d):
    pressed = d["pressed"]
    if pressed not in ("left", "right"):
        raise ValueError("Часы не читаются")
    return pad_target(d["clock"], d["C"], "right" if pressed == "left" else "left")


def near_pad(measurement):
    p = np.asarray(measurement["corners_world"])
    return (
        "left"
        if np.linalg.norm(p[2:].mean(0)) < np.linalg.norm(p[:2].mean(0))
        else "right"
    )


def white_to_move(measurement):
    # The live launcher plays White. Its button is the one nearer the base.
    return measurement["pressed"] != "unknown" and measurement["pressed"] != near_pad(
        measurement
    )
