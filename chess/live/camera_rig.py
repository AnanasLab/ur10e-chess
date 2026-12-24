"""Chess camera wiring. A stream name is the recorder's historical filename."""

import json
from pathlib import Path


CALIBRATIONS = json.loads(Path(__file__).with_name("cameras.json").read_text())
DEVICES = {c["device"]["index"]: c["device"] for c in CALIBRATIONS.values()}
# The fifth stream is recorded for review and has no calibrated world pose.
DEVICES[4] = dict(index=4, stream="shoulder_other", model="D415",
                  usb_serial="", serial="323522061135")
BY_STREAM = {d["stream"]: d for d in DEVICES.values()}
BY_SERIAL = {c["device"]["serial"]: name for name, c in CALIBRATIONS.items()}
# Keep the two historical snapshot JPEG indices (wrist, shoulder) first.
OVERVIEW = (2, 3, 0, 1)
NATIVE_SIZES = {c["device"]["index"]: tuple(c["size"]) for c in CALIBRATIONS.values()}


def calibration_for(stream, size, serial=None):
    """Select one sensor's measured optics at the capture size and its mount."""
    serial = BY_STREAM[stream]["serial"] if serial is None else serial
    if serial not in BY_SERIAL:
        raise ValueError(f"No world calibration for {stream}, RealSense {serial}")
    name = BY_SERIAL[serial]
    c = CALIBRATIONS[name]
    profile_key = "%dx%d" % tuple(size)
    optics = c if tuple(size) == tuple(c["size"]) else c.get("profiles", {}).get(profile_key)
    if optics is None:
        raise ValueError(f"No measured RGB profile for {stream}, RealSense {serial}, {profile_key}")
    return (dict(camera=name, stream=stream, serial=serial, size=list(size),
                 K=optics["K"], T_world_cam=c["T"]), optics["D"])
