import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detect import *


def seeds(im):
    cam = cams["wrist"]
    lines = cv.createLineSegmentDetector().detect(cv.cvtColor(im, cv.COLOR_RGB2GRAY))[0]
    if lines is None:
        return
    p = apply(np.linalg.inv(plane), unproject(cam, lines.reshape(-1, 2), 0.03)).reshape(
        -1, 2, 3
    )[:, :, :2]
    for a, b in p:
        length = np.linalg.norm(b - a)
        if min(abs(length - 0.4325), abs(length - 0.420)) > 0.014:
            continue
        u = (b - a) / length
        v = np.array([-u[1], u[0]])
        for sign in (-1, 1):
            for parity, half in enumerate((0.210, 0.21625)):
                center = (a + b) / 2 + sign * half * v
                for flip in (0, np.pi):
                    yield plane @ pose(
                        *center,
                        0.03,
                        np.arctan2(u[1], u[0]) + parity * np.pi / 2 + flip
                    )


def localize(im):
    cam = cams["wrist"]
    best = None
    try:
        best = board(im)
    except ValueError:
        pass
    if best is not None and best[0] > 0.84:
        return best
    for B in seeds(im):
        try:
            uv = project(cam, apply(B, np.c_[corners, np.zeros(4)]))
            if (uv < 0).any() or (uv >= im.shape[1::-1]).any():
                continue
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
