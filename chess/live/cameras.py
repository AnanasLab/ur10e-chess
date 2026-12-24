"""Live wrist images and optional simultaneous videos from the fixed and shoulder cameras."""

import http.client
import json
import os
import socket
import threading
import time
from pathlib import Path

import cv2 as cv
from camera_rig import DEVICES, NATIVE_SIZES, OVERVIEW

# Give V4L2 time for several exposures, then reopen a stalled capture while
# the caller still owns the camera. OpenCV otherwise waits ten seconds per read.
os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "2")


def camera_service_idle():
    c = http.client.HTTPConnection("127.0.0.1", 8765)
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(3)
        s.connect(f"/run/user/{os.getuid()}/sorbonne-camera.sock")
        c.sock = s
        c.request("GET", "/state", headers={"X-Camera": "1"})
        r = c.getresponse()
        d = json.loads(r.read())
    return (
        str(d["mode"]) == "off"
        and not d["busy"]
        and all(x["seconds"] is None for x in d["cams"])
    )


def video_path(i):
    device = DEVICES[i]
    matches = []
    for p in Path("/sys/class/video4linux").glob("video*"):
        d = (p / "device").resolve()
        try:
            if (p / "index").read_text().strip() != ("4" if i == 2 else "0"):
                continue
            if (
                not (d / "interface")
                .read_text()
                .strip()
                .endswith("Depth" if i == 2 else "RGB")
            ):
                continue
            if "Camera " + device["model"][1:] not in (d.parent / "product").read_text():
                continue
            idfile = d.parent / "serial"
            if (idfile.read_text().strip() if idfile.exists() else "") == device["usb_serial"]:
                matches.append("/dev/" + p.name)
        except OSError:
            continue
    if len(matches) != 1:
        raise RuntimeError((i, matches))
    return matches[0]


class Feed:
    def __init__(self, i, size, rate, path=None):
        self.sink = None
        self.frame = None
        self.count = 0
        self.written = 0
        self.error = None
        self.profile = None
        self.i = i
        self.stop = threading.Event()
        self.file = path
        self.rate = rate
        self.thread = threading.Thread(target=self.run, args=(size, rate), daemon=True)
        self.thread.start()

    def run(self, size, rate):
        v = None
        out = None
        start = None
        try:
            device = video_path(self.i)
            while not self.stop.is_set():
                if v is None:
                    v = cv.VideoCapture(device, cv.CAP_V4L2)
                    if not v.isOpened():
                        raise RuntimeError("video device unavailable")
                    for prop, val in zip((3, 4, 5, cv.CAP_PROP_BUFFERSIZE), (*size, rate, 2)):
                        v.set(prop, val)
                    self.profile = [int(v.get(3)), int(v.get(4)), v.get(5)]
                ok, im = v.read()
                if not ok:
                    self.error = "frame unavailable"
                    self.frame = None
                    v.release()
                    v = None
                    continue
                t = time.monotonic()
                if im[::16, ::16].std(axis=(0, 1)).min() < 9:
                    self.error = "uniform or invalid video frame"
                    continue
                self.count += 1
                self.error = None
                self.frame = (t, im)
                if self.sink is not None:
                    self.sink.push(t, im)
                if self.file:
                    if out is None:
                        start = t
                        out = cv.VideoWriter(
                            str(self.file),
                            cv.VideoWriter_fourcc(*"mp4v"),
                            self.rate,
                            im.shape[1::-1],
                        )
                        if not out.isOpened():
                            raise RuntimeError("could not start MP4 recording")
                    now = max(self.written, round((t - start) * self.rate) + 1)
                    saved = cv.rotate(im, cv.ROTATE_180) if self.i in (0, 1) else im
                    for _ in range(min(15, now - self.written)):
                        out.write(saved)
                        self.written += 1
        except BaseException as ex:
            self.error = str(ex)
        finally:
            if v is not None:
                v.release()
            if out is not None:
                out.release()

    def read(self, not_before=0, timeout=5):
        stop = time.monotonic() + timeout
        while time.monotonic() < stop:
            f = self.frame
            if f is not None and f[0] >= not_before and time.monotonic() - f[0] < 1.2:
                return f[1].copy()
            time.sleep(0.035)
        raise RuntimeError(f"cam_{self.i} unavailable: {self.profile} {self.error}")

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)


def open_overview(register):
    """Start the fixed cameras first and return the planner's snapshot order."""
    feeds = {}
    for i in (1, 0, 2, 3):
        size = NATIVE_SIZES[i]
        f = Feed(i, size, 15)
        register(f)
        if f.read(timeout=10).shape[1::-1] != size:
            raise RuntimeError(f"cam_{i}: ожидается разрешение {size}, получено {f.profile}")
        feeds[i] = f
    return [feeds[i] for i in OVERVIEW]


class Cameras:
    def __init__(self, folder, log):
        if not camera_service_idle():
            raise RuntimeError("Camera service already in use")
        self.feeds = {}
        self.log = log
        try:
            self.start(2, (848, 480), 8, None)
            for i, label in ((3, "shoulder"), (0, "side")):
                try:
                    self.start(i, (640, 480), 7, folder / f"{label}.mp4")
                except RuntimeError as ex:
                    self.log("video_unavailable", camera=i, reason=str(ex))
            if 3 not in self.feeds and 0 not in self.feeds:
                raise RuntimeError("Neither requested video view is available")
        except BaseException:
            self.close()
            raise

    def start(self, i, size, rate, path):
        f = Feed(i, size, rate, path)
        try:
            f.read(timeout=7)
        except RuntimeError:
            f.close()
            raise
        self.feeds[i] = f
        self.log("camera_started", camera=i, profile=f.profile)

    def wrist(self, not_before=0):
        return self.feeds[2].read(not_before)

    def close(self):
        for f in self.feeds.values():
            f.close()
            self.log("camera_closed", camera=f.i, frames=f.count, written=f.written)
