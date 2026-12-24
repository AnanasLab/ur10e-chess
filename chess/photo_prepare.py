"""Optional rebuild of the albedo texture and the default hand geometry."""

import cv2, numpy as np, scene, photo, json
from pathlib import Path

p = Path(__file__).resolve().parent
im = cv2.imread(str(p / "assets/ch_board.png")).astype("float32")
h, w = im.shape[:2]
y, x = np.indices((h, w))
i = np.floor((x - w / 2) / w * 0.4325 / 0.04423 + 4).astype(int)
j = np.floor((y - h / 2) / h * 0.420 / 0.04454 + 4).astype(int)
# Recover wood albedo from the two half-board photographs, suppress baked illumination.
for a in range(8):
    for b in range(8):
        mask = (i == a) & (j == b)
        pix = im[mask]
        mid = np.median(pix, axis=0)
        goal = np.array([170, 207, 230]) if (a + b) % 2 == 0 else np.array([43, 48, 62])
        im[mask] = goal + np.clip(pix - mid, -65, 65) * 0.75
cv2.imwrite(str(p / "photo_wood.jpg"), np.clip(im, 0, 255).astype("uint8"), [1, 96])
m, d, r, men = scene.build()


def pose(b):
    t = np.eye(4)
    t[:3, :3] = b.xmat.reshape(3, 3)
    t[:3, 3] = b.xpos
    return t


T = np.array(photo.L["camera"]["T"])
grip = {}
meshes = {}
for name, _, _ in json.loads((p / "arm_visual/parts.json").read_text()):
    if not name.startswith(("left_", "right_")):
        continue
    grip[name] = (np.linalg.inv(T) @ pose(d.body(name))).tolist()
    with (p / "arm_visual" / ("visual_" + name + "_0.msh")).open("rb") as f:
        nv, nn, nt, nf = np.fromfile(f, "<i4", 4)
        v = np.fromfile(f, "<f4", 3 * nv).reshape(-1, 3)
        f.seek(12 * nn + 8 * nt, 1)
        faces = np.fromfile(f, "<i4", 3 * nf).reshape(-1, 3)
    meshes[name + "v"] = v
    meshes[name + "f"] = faces
np.savez_compressed(p / "photo_hand.npz", **meshes)
(p / "photo_hand.json").write_text(json.dumps(grip))
