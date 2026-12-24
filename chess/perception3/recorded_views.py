"""Decode actual sensor pixels using their recorder identity and RGB profile."""

import json
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live"))
from camera_rig import calibration_for


@lru_cache(maxsize=32)
def recording_devices(folder):
    devices = {}
    path = folder / "moves.jsonl"
    if path.exists():
        with path.open() as log:
            for line in log:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["event"] == "started":
                    break
                if row["event"] == "camera":
                    devices[row["name"]] = row
    return devices


def calibrated_view(stream, bgr, *, serial=None, rotated_180=False):
    view, distortion = calibration_for(stream, bgr.shape[1::-1], serial)
    if rotated_180:
        bgr = cv2.rotate(bgr, cv2.ROTATE_180)
    rectified = cv2.undistort(bgr, np.asarray(view["K"]), np.asarray(distortion))
    return view, cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB)
