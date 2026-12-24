"""Estimate board, pieces and button from two calibrated RGB frames."""

from geometry import *
import sys

sys.path.insert(0, str(ROOT))
import vision, real_clock, rocker
from functools import lru_cache

corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 4 * PITCH


def glyphs(im):
    g = cv.cvtColor(im, cv.COLOR_RGB2GRAY)
    ink = cv.morphologyEx(g, cv.MORPH_BLACKHAT, np.ones((13, 13), np.uint8))
    y, x = np.mgrid[:420, :432]
    mask = (
        (abs(x - 216) < 210)
        & (abs(y - 210) < 204)
        & ((abs(x - 216) > 185) | (abs(y - 210) > 185))
    )
    v = ink[mask].astype(float)
    return v / (np.linalg.norm(v) + 1e-8)


reference = glyphs(
    cv.resize(cv.imread(str(ROOT / "photo_wood.jpg"))[:, :, ::-1], (432, 420))
)


def board(im):
    cam = cams["wrist"]
    r, g, b = im.astype(np.int16).transpose(2, 0, 1)
    mask = np.uint8((r > 86) & (r - b > 12) & (g > 52))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    c = max(
        cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0],
        key=cv.contourArea,
    )
    points = apply(np.linalg.inv(plane), unproject(cam, c[:, 0], 0.03))[:, :2]
    (x, y), _, angle = cv.minAreaRect(np.float32(points))
    best = None
    for i in range(4):
        B = plane @ pose(x, y, 0.03, np.deg2rad(angle + i * 90))
        try:
            for _ in range(2):
                uv = project(cam, apply(B, np.c_[corners, np.zeros(4)]))
                H = vision.locate(im, uv)
                q = vision.project(np.linalg.inv(H), vision.CORNERS)
                p = apply(np.linalg.inv(plane), unproject(cam, q, 0.03))[:, :2]
                dx = p[1] + p[2] - p[0] - p[3]
                B = plane @ pose(*p.mean(0), 0.03, np.arctan2(dx[1], dx[0]))
            uv = project(cam, apply(B, np.c_[corners, np.zeros(4)]))
            M = cv.getPerspectiveTransform(
                np.float32(uv), np.float32(corners * [1000, -1000] + [216, 210])
            )
            score = reference @ glyphs(cv.warpPerspective(im, M, (432, 420)))
            if best is None or score > best[0]:
                best = score, B
        except (ValueError, cv.error, np.linalg.LinAlgError):
            continue
    if best is None:
        raise ValueError("Не вижу сетку")
    return best


@lru_cache(None)
def net():
    return cv.dnn.readNetFromONNX(str(Path(__file__).with_name("pieces.onnx")))


def logits(im, B, model=None):
    model = net() if model is None else model
    x, d = inputs(im, B)
    x = x.transpose(0, 3, 1, 2).astype("f") / 255
    out = []
    for k in range(4):
        R = np.linalg.matrix_power(np.array([[0, 1], [-1, 0]], "f"), k)
        model.setInput(np.ascontiguousarray(np.rot90(x, k, (2, 3))), "rgb")
        model.setInput(d @ R, "slope")
        z = model.forward()
        for j in (13, 15):
            z[:, j : j + 2] = z[:, j : j + 2] @ R.T
        out.append(z)
    return np.mean(out, 0)


def pieces(im, B, model=None):
    z = logits(im, B, model)
    return {
        NAMES[i]: dict(
            symbol=SYMS[k],
            x=float(XY[i, 0] + 0.005 * v[13]),
            y=float(XY[i, 1] + 0.005 * v[14]),
            yaw=float(np.arctan2(v[16], v[15])),
        )
        for i, v in enumerate(z)
        if (k := v[:13].argmax())
    }


def clock(pair):
    m = real_clock.measure(
        *pair, {k: dict(c, D=[0.0] * 5) for k, c in cams.items()}, plane
    )
    if m["pressed"] == "unknown":
        return rocker.predict(pair[0])
    p = np.array(m["corners_world"])
    n = plane[:3, 2]
    x = p[:2].mean(0) - p[2:].mean(0)
    x -= n * (n @ x)
    x /= np.linalg.norm(x)
    C = np.eye(4)
    C[:3, :3] = np.c_[x, np.cross(n, x), n]
    C[:3, 3] = p.mean(0) - C[:3, :3] @ [
        0.0008 if m["pressed"] == "right" else -0.0008,
        0.024,
        0,
    ]
    C[:3, 3] -= n * ((C[:3, 3] - plane[:3, 3]) @ n)
    return C, m["pressed"]


def observe(pair, *, perception=None):
    if perception is None:
        _, B = board(pair[0])
        found = pieces(pair[0], B)
    else:
        B, found = perception(pair[0])
    C, pressed = clock(pair)
    result = sides(B, C, pressed)
    point = apply(C, [-0.028 if result["robot_pad"] == "left" else 0.028, 0.024, 0.048])
    return dict(
        result,
        B=B,
        C=C,
        point=point,
        pressed=pressed,
        pieces=found,
        stock=[],
        reserved=[],
    )
