"""Measure render appearance and visibility of the clock. All inputs stay local."""

import argparse, json
from pathlib import Path
import cv2, numpy as np

P = Path(__file__).resolve().parent
L = json.loads((P / "layout.json").read_text())
K = np.array(L["camera"]["K"])
B = np.array(L["board"])
T = np.linalg.inv(L["camera"]["T"]) @ B


def square_colors(img):
    groups = [[], []]
    for j in range(2, 6):
        for i in range(8):
            x, y = (np.array([i, j]) - 3.5) * [0.04423, 0.04454]
            px, py, z = K @ (T @ [x, y, 0, 1])[:3]
            u, v = round(px / z), round(py / z)
            groups[(i + j) % 2].append(
                np.median(img[v - 9 : v + 10, u - 9 : u + 10, ::-1], axis=(0, 1))
            )
    return np.array(groups)


def slope(img):
    # Fixed crop applies only to the surveyed overview. Fit the centre of the
    # pale rocker over its middle 60 rows, away from the rounded corners.
    roi = img[210:365, 395:520]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 95)).astype("uint8")
    n, l, st, c = cv2.connectedComponentsWithStats(mask)
    ids = [i for i in range(1, n) if c[i, 0] < 60 and st[i, 4] > 300]
    if not ids:
        return np.nan
    i = max(ids, key=lambda i: st[i, 4])
    y, x = np.where(l == i)
    mid = np.abs(y - y.mean()) < 30
    return float(np.polyfit(y[mid], x[mid], 1)[0])


def check(real, render, jobs, frames, count):
    raw = cv2.imread(str(real))
    ref = cv2.undistort(raw, K, np.array(L["camera"]["D"]))
    sim = cv2.imread(str(render))
    colors = []
    a, b = square_colors(ref), square_colors(sim)
    for k, name in enumerate(["dark", "light"]):
        colors.append(
            dict(
                color=name,
                squares=16,
                real_median_rgb=np.median(a[k], 0).tolist(),
                render_median_rgb=np.median(b[k], 0).tolist(),
                median_abs_difference_rgb=np.median(abs(a[k] - b[k]), 0).tolist(),
            )
        )
    data = []
    for i, line in enumerate(jobs.open()):
        if i >= count:
            break
        j = json.loads(line)
        img = cv2.imread(str(frames / Path(j["output"]).name))
        if img is None or img.shape != (720, 1280, 3):
            raise ValueError(j["output"])
        data.append([i, np.sign(j["tilt"]), slope(img)])
    d = np.array(data)
    train = d[d[:, 0] % 100 >= 15]
    test = d[d[:, 0] % 100 < 10]
    med = np.array([np.nanmedian(train[train[:, 1] == s, 2]) for s in [-1, 0, 1]])
    pred = np.argmin(abs(test[:, 2, None] - med), axis=1) - 1
    ok = (test[:, 1] == pred) & np.isfinite(test[:, 2])
    return dict(
        empty_middle_ranks=colors,
        images_checked=len(data),
        clock=dict(
            method="Nearest training median of rocker dx/dy in the fixed wrist crop. Diagnostic only.",
            median_dx_dy_negative_neutral_positive=med.tolist(),
            train=len(train),
            test=len(test),
            correct=int(ok.sum()),
            raw_real_dx_dy=slope(raw),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["real", "render", "jobs", "frames"]:
        p.add_argument(name, type=Path)
    p.add_argument("--count", type=int, default=300)
    print(json.dumps(check(**vars(p.parse_args())), indent=2, allow_nan=False))
