"""Project an isolated CAD mesh to measure the portion visible in a camera image."""

import ctypes as ct, functools, hashlib, subprocess, tempfile
from pathlib import Path
import numpy as np


@functools.lru_cache(None)
def raster():
    src = Path(__file__).with_name("depth.c")
    with tempfile.TemporaryDirectory(prefix="chess-depth-") as d:
        lib = Path(d) / "depth.so"
        subprocess.run(
            ["cc", "-O3", "-shared", "-fPIC", str(src), "-o", str(lib)], check=True
        )
        f = ct.CDLL(str(lib)).raster
    f.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 3
    f.restype = None
    return f


@functools.lru_cache(None)
def faces(root, name):
    return np.fromfile(
        root / "variable/v2" / (name + ".stl"), dtype="(4,3)f4,u2", offset=84
    )["f0"][:, 1:].astype("float64")


def target(root, j, T, name, visible, base):
    tri = faces(root, name)
    m = np.linalg.inv(j["T_world_cam"]) @ T
    xyz = np.einsum("ij,akj->aki", m[:3, :3], tri) + m[:3, 3]
    uv = np.einsum("ij,akj->aki", np.asarray(j["K"]), xyz)
    if np.min(uv[:, :, 2]) <= 0:
        return 0.0, False
    uv[:, :, :2] /= uv[:, :, 2:]
    low = uv[:, :, :2].min((0, 1))
    high = uv[:, :, :2].max((0, 1))
    xy = np.floor(low).astype(int)
    wh = np.ceil(high).astype(int) - xy + 1
    if max(wh) > 4096:
        return 0.0, False
    uv[:, :, :2] -= xy
    uv = np.ascontiguousarray(uv)
    depth = np.full(wh[::-1], np.inf, np.float32)
    face = np.full(wh[::-1], -1, np.int32)
    raster()(
        *map(int, wh), len(uv), uv.ctypes.data, depth.ctypes.data, face.ctypes.data
    )
    area = np.count_nonzero(face >= 0)
    x, y = np.rint(base).astype(int)
    h, w = visible.shape
    return min(1.0, float(visible.sum()) / max(1, area)), bool(
        0 <= x < w and 0 <= y < h and visible[y, x]
    )
