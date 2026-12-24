"""Measure contour-to-image-edge distance on both cameras. Downloads are data only."""

import sys, json
from pathlib import Path
import cv2 as cv, numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import *

HERE = Path(__file__).resolve().parent
models = Path(sys.argv[1])
names = ["Pawn", "Knight", "Bishop", "Rook", "Queen", "King"]
heights = [42.9, 55, 63, 48, 75, 84]
labels = [
    "Previous",
    "Staunton",
    "Duchamp",
    "Blender",
    "Video fit",
    "Regulation",
    "Stereo",
]
f = sorted((ROOT / "runs/real-20261210-175657").glob("*-0.jpg"))[0]
j = json.loads(f.with_name(f.name[:-6] + ".json").read_text())
B = np.array(j["B"])


def load(k, t):
    name = names[k]
    path = [
        ROOT / "assets" / ("pnbrqk"[k] + ".stl"),
        models / "Source/Staunton" / name / (name + ".STL"),
        models / "Source/Readymake_Duchamp_Chess_Set" / (name.lower() + ".stl"),
        models / "Stls" / (name + ".stl"),
        HERE / "assets" / ("pnbrqk"[k] + ".stl"),
        HERE / "regulation" / ("pnbrqk"[k] + ".stl"),
        HERE / "metric" / ("pnbrqk"[k] + ".stl"),
    ][t]
    a = (
        np.fromfile(path, offset=84, dtype="(4,3)f4,u2")["f0"][:, 1:]
        .reshape(-1, 3)
        .astype(float)
    )
    if t == 1:
        a = a[:, [0, 2, 1]] * [1, -1, 1]
    a[:, 2] -= a[:, 2].min()
    a *= ([42.9, 55, 63, 48, 81, 96][k] if t == 6 else heights[k]) / a[:, 2].max()
    base = a[a[:, 2] < heights[k] * 0.14, :2]
    a[:, :2] -= (base.min(0) + base.max(0)) / 2
    return a / 1000


def match(k, t, sq, cam, im, dist):
    p = j["pieces"][sq]
    x, y = p["x"], p["y"]
    a = load(k, t)
    mid = project(cam, apply(B, [[x, y, heights[k] / 2000]]))[0].round().astype(int)
    origin = mid - [68, 81]
    u, v = origin
    best = 1e9
    for angle in np.arange(8 if k == 1 else 2) * np.pi / 4 + p["yaw"]:
        uv = project(cam, apply(B @ pose(x, y, 0, angle), a)) - origin
        mask = np.zeros((162, 136), np.uint8)
        for tri in np.int32(np.rint(uv * 16)).reshape(-1, 3, 2):
            cv.fillConvexPoly(mask, tri, 255, shift=4)
        edge = cv.morphologyEx(mask, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        yy, xx = np.nonzero(edge)
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                score = np.minimum(8, dist[v + yy + dy, u + xx + dx]).mean()
                if score < best:
                    best = score
                    tile = im[v : v + 162, u : u + 136].copy()
                    tile[yy + dy, xx + dx] = [40, 230, 110]
    return float(best), tile


report = {}
for idx, tag in enumerate(["wrist", "shoulder_down"]):
    cam = cams[tag]
    im = pinhole(cv.imread(str(f.with_name(f.name[:-5] + str(idx) + ".jpg"))), cam)
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    edge = cv.Canny(g, 18, 44)
    dist = cv.distanceTransform(255 - edge, cv.DIST_L2, 5)
    canvas = Image.new("RGB", (1400, 1783), "#161c25")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 25)
    for k, name in enumerate(names):
        draw.text((195 + k * 201, 15), name, font=font)
    report[tag] = {}
    for t, label in enumerate(labels):
        draw.text((10, 138 + t * 246), label, font=font)
        scores = []
        for k, (w, b) in enumerate(
            zip(
                ["d2", "b1", "c1", "a1", "d1", "e1"],
                ["e7", "g8", "f8", "h8", "d8", "e8"],
            )
        ):
            sw, tile = match(k, t, w, cam, im, dist)
            sb, _ = match(k, t, b, cam, im, dist)
            scores.append(round((sw + sb) / 2, 3))
            canvas.paste(
                Image.fromarray(tile[:, :, ::-1]).resize((196, 234)),
                (180 + k * 201, 50 + t * 246),
            )
        report[tag][label] = scores
        print(tag, label, scores, flush=True)
    canvas.save(HERE / (tag + "-outlines.jpg"), quality=94)
(HERE / "mesh-scores.json").write_text(json.dumps(report, indent=2))
