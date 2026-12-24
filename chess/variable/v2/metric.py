"""Fit crown heights from archived stereo. Preserve the measured pawn and the foot planes."""

from pathlib import Path
import numpy as np

D = Path(__file__).parent
out = D / "metric"
out.mkdir(exist_ok=True)
for k in "pnbrqk":
    src = D / "regulation" / (k + ".stl")
    dst = out / src.name
    dst.write_bytes(src.read_bytes())
    if k not in "kq":
        continue
    data = np.memmap(dst, offset=84, mode="r+", dtype="(4,3)f4,u2")
    v = data["f0"][:, 1:]
    v[:, :, :2] *= 36 / 35
    old, new = (
        ([0, 17, 45, 70, 84], [0, 17, 51, 80, 96])
        if k == "k"
        else ([0, 17, 45, 67, 75], [0, 17, 48, 73, 81])
    )
    v[:, :, 2] = np.interp(v[:, :, 2] * 1000, old, new) * 0.001
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    data["f0"][:, 0] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    data.flush()
