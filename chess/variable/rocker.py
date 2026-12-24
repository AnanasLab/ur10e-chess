"""Estimate tilt from perspective when the second camera cuts off the clock."""

from geometry import *
import sys

sys.path.insert(0, str(ROOT))
import real_clock
from functools import lru_cache

cam = dict(cams["wrist"], D=[0.0] * 5)


def features(im):
    n = plane[:3, 2]
    for _, C, level in real_clock.seed(im, cam, plane):
        try:
            a, u = real_clock.rays(im, cam, C, level)
        except (ValueError, cv.error):
            continue
        p = a + u * (((plane[:3, 3] - a) @ n + 0.0455) / (u @ n))[:, None]
        x = p[:2].mean(0) - p[2:].mean(0)
        length = np.linalg.norm(x)
        if not 0.080 < length < 0.102:
            continue
        x /= length
        y = np.cross(n, x)
        widths = (p[[0, 3]] - p[[1, 2]]) @ y
        if max(abs(widths - 0.027)) > 0.006:
            continue
        center = p.mean(0)
        C[:3, :3] = np.c_[x, y, n]
        C[:3, 3] = center - 0.024 * y - 0.0455 * n
        sx, sy, _ = (a - center) @ C[:3, :3]
        skew = (p[[0, 3]] - p[[1, 2]]) @ x
        shape = np.r_[1, (length - 0.091) * 1000, (widths - 0.027) * 1000, skew * 1000]
        return C, np.outer([1, sx, sy, sx * sy, sx * sx, sy * sy], shape).ravel()
    raise ValueError("Не вижу контур клавиши")


weights = Path(__file__).with_name("tilt.npy")


@lru_cache(None)
def model():
    return np.load(weights)


def predict(im):
    C, f = features(im)
    score = float(f @ model())
    if abs(score) < 0.65:
        raise ValueError("Наклон неразличим")
    return C, "right" if score > 0 else "left"


if __name__ == "__main__":
    X = []
    Y = []
    for path in sorted(Path(sys.argv[1]).glob("*-wrist.jpg")):
        if int(path.name[:5]) % 10 == 0:
            continue
        j = json.loads(path.with_name(path.name[:5] + ".json").read_text())
        try:
            C, f = features(cv.imread(str(path))[:, :, ::-1].copy())
        except ValueError:
            continue
        true = np.array(j["T_world_clock"])
        X.append(f)
        Y.append(np.sign(j["tilt"] * (C[:3, 0] @ true[:3, 0])))
    X = np.array(X)
    w = np.linalg.solve(X.T @ X + 0.2 * np.eye(X.shape[1]), X.T @ Y)
    np.save(weights, w)
    print(len(X), np.mean(np.sign(X @ w) == Y))
