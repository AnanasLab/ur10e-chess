"""RGB chess detector. No game state, engine or simulator inputs at inference.

A small YOLO-v1-style detector uses the physical grid as its 8x8 output grid.
Each cell predicts presence/class, the disk center and diameter, and knight yaw.
The two calibration quadrilaterals are rough regions in a fixed camera view.
The 49 internal checker intersections refine the board homography per frame.
"""

from functools import lru_cache
from pathlib import Path
import json
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SYMS = ".PNBRQKpnbrqk"
P = 64
CORNERS = np.float32([[0, 512], [512, 512], [512, 0], [0, 0]])
GRID = np.float32([[i * P, j * P] for j in range(1, 8) for i in range(1, 8)])
NAMES = [chr(97 + i) + str(8 - j) for j in range(8) for i in range(8)]
XY = np.float32([[i - 3.5, 3.5 - j] for j in range(8) for i in range(8)])


def project(h, pts):
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), h).reshape(-1, 2)


def locate(rgb, approx):
    # Signed saddle response rejects contours from round pieces, including
    # their shadows. Use robust fitting so missing intersections are harmless.
    h = cv2.getPerspectiveTransform(np.float32(approx), CORNERS)
    gray = cv2.warpPerspective(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), h, (512, 512))
    g = cv2.GaussianBlur(gray.astype("f"), (7, 7), 1.25)
    k = np.r_[-np.ones(7), np.ones(7)].astype("f") / 7
    s = cv2.sepFilter2D(g, -1, k, k)
    src = []
    dst = []
    for idx, (u, v) in enumerate(GRID.astype(int)):
        sign = 1 if idx % 2 == 0 else -1
        patch = sign * s[v - 23 : v + 24, u - 23 : u + 24]
        y, x = np.unravel_index(patch.argmax(), patch.shape)
        if patch[y, x] < 25 or min(x, y, 46 - x, 46 - y) < 1:
            continue

        def delta(a, b, c):
            return 0.5 * (a - c) / min(-1.0e-6, a + c - 2 * b)

        dx = delta(*patch[y, x - 1 : x + 2])
        dy = delta(*patch[y - 1 : y + 2, x])
        src.append([u + x - 23 + dx - 0.5, v + y - 23 + dy - 0.5])
        dst.append([u, v])
    if len(src) < 12:
        raise ValueError("Insufficient checker intersections")
    r, m = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 1.8)
    if r is None or m.sum() < 12:
        raise ValueError("Board homography is ambiguous")
    return r @ h


def patches(rgb, cal):
    h = locate(rgb, cal["board"])
    b = cv2.warpPerspective(
        rgb, np.array([[1, 0, 16], [0, 1, 16], [0, 0, 1]]) @ h, (544, 544)
    )
    chips = np.stack(
        [b[j : j + 96, i : i + 96] for j in range(0, 512, P) for i in range(0, 512, P)]
    )
    c = cv2.getPerspectiveTransform(
        np.float32(cal["clock"]), np.float32([[0, 80], [160, 80], [160, 0], [0, 0]])
    )
    clock = cv2.warpPerspective(rgb, c, (160, 80))
    return chips, clock, project(np.linalg.inv(h), CORNERS)


@lru_cache
def nets():
    return cv2.dnn.readNetFromONNX(str(HERE / "vision_grid.onnx"))


def prob(logits):
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def detect(rgb, cal=None):
    if cal is None:
        cal = json.loads((HERE / "vision_cal.json").read_text())
    chips, clock, corners = patches(rgb, cal)
    grid = nets()
    grid.setInput(chips.transpose(0, 3, 1, 2).astype("f") / 255, "rgb")
    grid.setInput(XY / 4, "xy")
    y = grid.forward()
    side = clock_probs(clock)
    probs = prob(y[:, :13])
    out = {}
    for i, k in enumerate(probs.argmax(1)):
        if not k:
            continue
        x, y0 = (XY[i] + y[i, 13:15] / 10) * cal["pitch"]
        yaw = np.arctan2(y[i, 16], y[i, 15]) if SYMS[k].lower() == "n" else 0.0
        out[NAMES[i]] = dict(
            symbol=SYMS[k],
            x=float(x),
            y=float(y0),
            yaw=float(yaw),
            confidence=float(probs[i, k]),
            diameter=float(y[i, 17] * 0.03),
        )
    return dict(
        pieces=out,
        pressed=(
            ["left", "right", "unknown"][side.argmax()]
            if side.max() > 0.58
            else "unknown"
        ),
        clock_confidence=float(side.max()),
        corners=corners.tolist(),
    )


def clock_probs(clock):
    # The white rocker has opposite image slopes at the two mechanical stops.
    # Means fitted on synthetic stop and neutral examples in the calibrated view.
    g = cv2.cvtColor(clock, cv2.COLOR_RGB2GRAY)[:39, 47:110].astype(float)
    w = np.clip((g - 95) / 85, 0, 1)
    if np.min(w.sum(0)) < 6:
        return np.array([0.0, 0.0, 1.0])
    y = (np.arange(39)[:, None] * w).sum(0) / w.sum(0)
    slope, offset = np.polyfit(np.arange(len(y)), y, 1)
    if np.std(y - offset - slope * np.arange(len(y))) > 2:
        return np.array([0.0, 0.0, 1.0])
    return prob(-0.5 * ((slope - np.array([-0.0245, 0.0215, -0.0015])) / 0.005) ** 2)


@lru_cache
def yolo_net():
    return cv2.dnn.readNetFromONNX(str(HERE / "vision_yolo.onnx"))


def yolo_boxes(rgb, threshold=0.18):
    """YOLOv8 disk boxes in original pixels. Input is stretched to 512 square."""
    net = yolo_net()
    net.setInput(cv2.dnn.blobFromImage(rgb, 1 / 255, (512, 512)))
    y = net.forward()[0].T
    scores = y[:, 4:].max(1)
    idx = scores >= threshold
    y = y[idx]
    scores = scores[idx]
    boxes = y[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] * 0.5
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), threshold, 0.42)
    scale = np.array([rgb.shape[1], rgb.shape[0]] * 2) / 512
    return [
        dict(
            symbol=SYMS[1 + int(y[i, 4:].argmax())],
            confidence=float(scores[i]),
            **dict(zip(("x", "y", "w", "h"), map(float, y[i, :4] * scale))),
        )
        for i in np.asarray(keep).flatten()
    ]


def detect_yolo(rgb, cal=None, detail=True, *, prepared=None):
    """YOLOv8 supplies occupancy, color and raw class. Optional close-ups refine type and yaw."""
    if cal is None:
        cal = json.loads((HERE / "vision_cal.json").read_text())
    chips, clock, corners = prepared if prepared is not None else patches(rgb, cal)
    board = (
        chips[:, 16:80, 16:80]
        .reshape(8, 8, 64, 64, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(512, 512, 3)
    )
    grid = nets()
    grid.setInput(chips.transpose(0, 3, 1, 2).astype("f") / 255, "rgb")
    grid.setInput(XY / 4, "xy")
    y = grid.forward()
    out = {}
    side = clock_probs(clock)
    for box in yolo_boxes(board):
        i = int(box["x"] // 64)
        j = int(box["y"] // 64)
        if not (0 <= i < 8 and 0 <= j < 8):
            continue
        n = 8 * j + i
        key = NAMES[n]
        if key in out and out[key]["confidence"] >= box["confidence"]:
            continue
        x, y0 = (XY[n] + y[n, 13:15] / 10) * cal["pitch"]
        yaw = np.arctan2(y[n, 16], y[n, 15]) if box["symbol"].lower() == "n" else 0.0
        out[key] = dict(
            symbol=box["symbol"],
            confidence=box["confidence"],
            x=float(x),
            y=float(y0),
            yaw=float(yaw),
            diameter=float(box["w"] / 64 * cal["pitch"][0]),
        )
    if detail:
        import vision_detail

        for key, p in vision_detail.scores(chips, out).items():
            o = out[key]
            k = "pnbrqk"[p[:6].argmax()]
            o.update(
                yolo_symbol=o["symbol"],
                yolo_confidence=o["confidence"],
                grid_yaw=o["yaw"],
                symbol=k.upper() if o["symbol"].isupper() else k,
                confidence=float(min(o["confidence"], p[:6].max())),
                yaw=float(np.arctan2(p[7], p[6])) if k == "n" else 0.0,
            )
    return dict(
        pieces=out,
        pressed=["left", "right", "unknown"][side.argmax()],
        clock_confidence=float(side.max()),
        corners=corners.tolist(),
    )
