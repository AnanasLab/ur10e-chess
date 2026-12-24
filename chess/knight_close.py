"""Measure the long axis of a knight head in a stationary wrist close-up."""
import json
from functools import lru_cache
from refine import tensor
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
CAM = json.loads((ROOT / "live/cameras.json").read_text())["wrist"]
HOME = json.loads((ROOT / "live/home.json").read_text())["tcp"]


def pose(p):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_rotvec(p[3:]).as_matrix()
    t[:3, 3] = p[:3]
    return t


def rectification(tcp, board, piece):
    # Reproject at head height, so angles are already in the board frame.
    camera = pose(tcp) @ np.linalg.inv(pose(HOME)) @ CAM["T"]
    t = np.linalg.inv(camera) @ board
    corners = np.float64([[-1, 1], [1, 1], [1, -1], [-1, -1]])
    xy = corners * .030 + [piece["x"], piece["y"]]
    points = np.c_[xy, np.full(4, piece.get("z", 0.) + .048)]
    uv = cv.projectPoints(points, cv.Rodrigues(t[:3, :3])[0], t[:3, 3],
                          np.asarray(CAM["K"]), np.asarray(CAM["D"]))[0][:, 0]
    h = cv.getPerspectiveTransform(np.float32(uv), np.float32(120 + corners * [120, -120]))
    return h


def head_view(rgb, tcp, board, piece):
    return cv.warpPerspective(rgb, rectification(tcp, board, piece), (240, 240))


def edges(rgb):
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype(np.float32)
    return tensor(np.sqrt(gray), .12, 1.5)


@lru_cache(None)
def reference(white):
    name = "white" if white else "black"
    image = cv.imread(str(ROOT / "evidence/pregrasp" / (name + ".png")))
    template = edges(image[:, :, ::-1])
    template[:3] = template[-3:] = 0
    template[:, :3] = template[:, -3:] = 0
    return template


def axis(chip, white):
    # The reference is rectified at 4 px/mm with the muzzle pointing right.
    # Rotate the observation, preserving the reference's oriented gradients.
    template = reference(white)
    size = (212, 148)

    def search(angles):
        best = (-1., None, None)
        for angle in angles:
            m = cv.getRotationMatrix2D((120, 120), -float(angle), 1)
            m[:, 2] += np.asarray(size)/2 - 120
            image = cv.warpAffine(chip, m, size)
            scores = cv.matchTemplate(edges(image), template, cv.TM_CCORR_NORMED)
            _, score, _, pos = cv.minMaxLoc(scores)
            if score > best[0]:
                center = np.asarray(pos) + np.asarray(template.shape[1::-1])/2
                best = score, angle, cv.invertAffineTransform(m) @ np.r_[center, 1.]
        return best

    _, coarse, _ = search(range(-180, 180, 5))
    score, angle, center = search(range(coarse-5, coarse+6))
    if not np.isfinite(score) or score < .35:
        raise ValueError(f"Голова коня не различима на крупном плане (сходство {score:.2f})")
    return float(np.deg2rad((angle+180) % 360-180)), center, float(score)
