"""Populate the existing 128-entry per-square fit cache while YOLO runs."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import refine, vision

pool = ThreadPoolExecutor(4)


@contextmanager
def parallel():
    original = vision.detect_yolo

    def detect(im, cal, *args, **kwargs):
        chips, _, _ = vision.patches(im, cal)
        futures = [pool.submit(refine.fit, chip, i) for i, chip in enumerate(chips)]
        try:
            return original(im, cal, *args, **kwargs)
        finally:
            for f in futures:
                f.result()

    vision.detect_yolo = detect
    try:
        yield
    finally:
        vision.detect_yolo = original
