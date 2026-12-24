"""Regression on physical board corners in native snapshots and game-six video."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "perception3"))
from evaluate_video import frames
from recorded_views import calibrated_view
from camera_rig import calibration_for

# Three visible grid intersections: a3/b4, g3/h4 and a5/b6. Pixel seeds
# marked on the original sensor images, in the same order on each camera.
LANDMARKS = {
    "native": {
        "left": [(622, 385), (680, 281), (576, 374)],
        "right": [(600, 344), (627, 436), (651, 339)],
        "wrist": [(604, 333), (826, 365), (615, 259)],
        "shoulder_down": [(822, 814), (1173, 861), (849, 733)],
    },
    "game6": {
        "left": [(321, 221), (355, 153), (292, 215)],
        "right": [(295, 220), (315, 271), (325, 216)],
        "wrist": [(648, 352), (871, 375), (656, 278)],
        "shoulder_down": [(888, 840), (1250, 877), (907, 755)],
    },
}
POINTS = np.array([[-3, -1, 0], [3, -1, 0], [-3, 1, 0]]) * [0.04423, 0.04454, 1]
VIDEO_STILLS = ROOT.parent / "chess-design/camera-renders"


def samples(source):
    if source == "native":
        board = json.loads((ROOT.parent / "real/before.json").read_text())["board"]
    else:
        path = ROOT / "runs/real-20261211-004129/1796939168014294000.json"
        board = json.loads(path.read_text())["B"]
    for i, (name, pixels) in enumerate(LANDMARKS[source].items()):
        path = (ROOT.parent / f"real/before{i}.png" if source == "native"
                else VIDEO_STILLS / f"real-{name}.png")
        bgr = cv.imread(str(path))
        gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
        measured = cv.cornerSubPix(gray, np.array(pixels, np.float32), (4, 4), (-1, -1),
                                   (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 40, 0.01))
        yield name, bgr, board, measured


def project(view, distortion, board):
    transform = np.linalg.solve(view["T_world_cam"], board)
    rotation, _ = cv.Rodrigues(transform[:3, :3])
    return cv.projectPoints(POINTS, rotation, transform[:3, 3], np.array(view["K"]),
                            np.array(distortion))[0][:, 0]


class CameraBinding(unittest.TestCase):
    def test_live_overview_uses_native_devices_in_snapshot_order(self):
        from cameras import open_overview
        from camera_rig import NATIVE_SIZES
        from recording import Recording

        def feed(i, size, rate):
            f = Mock(i=i, profile=[*size, rate])
            f.read.return_value.shape = (*size[::-1], 3)
            return f

        registered = []
        with patch("cameras.Feed", side_effect=feed):
            normal = open_overview(registered.append)
        recorder = Recording.__new__(Recording)
        recorder.feeds, recorder.writers = {}, {}
        recorder.folder = ROOT
        recorder.log = Mock()
        recorder.check = Mock()
        with (patch("recording.camera_service_idle", return_value=True),
              patch("cameras.Feed", side_effect=feed),
              patch("recording.Feed", side_effect=feed),
              patch("recording.Writer", side_effect=lambda *a: Mock(n=15))):
            recorded = recorder.open()
        for group in (normal, recorded):
            self.assertEqual([f.i for f in group], [2, 3, 0, 1])
            self.assertEqual([f.profile[:2] for f in group],
                             [[1280, 720], [1920, 1080], [1280, 800], [1280, 800]])
            self.assertEqual([f.profile[2] for f in group], [15] * 4)
        self.assertEqual({f.i for f in registered}, set(NATIVE_SIZES))
        self.assertTrue(all(f is recorder.feeds[f.i] for f in recorded))

    def test_real_grid_in_both_rgb_profiles(self):
        for source in LANDMARKS:
            for name, bgr, board, observed in samples(source):
                with self.subTest(source=source, stream=name):
                    view, distortion = calibration_for(name, bgr.shape[1::-1])
                    error = np.linalg.norm(project(view, distortion, board) - observed, axis=1)
                    self.assertLess(error.max(), 7.0)
                    if name in ("left", "right"):
                        other = "left" if name == "right" else "right"
                        v, d = calibration_for(other, bgr.shape[1::-1])
                        wrong = np.linalg.norm(project(v, d, board) - observed, axis=1)
                        self.assertGreater(wrong.mean(), 50.0)

    def test_decoder_uses_legacy_rotation_and_explicit_sensor_identity(self):
        # Use lossless video fixtures made from decoded game frames, so one
        # extra or missing display rotation is observable in the RGB itself.
        with tempfile.TemporaryDirectory() as directory:
            for tagged in (False, True):
                folder = Path(directory) / str(tagged)
                folder.mkdir()
                events = []
                expected = {}
                caps = {}
                try:
                    for stream, bgr, _, _ in samples("game6"):
                        side = stream in ("left", "right")
                        file = ({"left": "right", "right": "left"}.get(stream, stream)
                                if tagged else stream)
                        view, rgb = calibrated_view(stream, bgr)
                        expected[file] = view, rgb
                        events.append(dict(event="camera", name=file))
                        if tagged:
                            events[-1].update(serial=view["serial"], rotated_180=False)
                        path = str(folder / (file + ".avi"))
                        writer = cv.VideoWriter(path, cv.VideoWriter_fourcc(*"FFV1"),
                                                15, bgr.shape[1::-1])
                        self.assertTrue(writer.isOpened())
                        writer.write(cv.rotate(bgr, cv.ROTATE_180) if side and not tagged else bgr)
                        writer.release()
                        caps[file] = cv.VideoCapture(path)
                    (folder / "moves.jsonl").write_text("\n".join(map(json.dumps, events)))
                    actual = frames(folder, 0, caps)
                    self.assertEqual(len(actual), 4)
                    for view, rgb in actual:
                        ref, pixels = expected[view["stream"]]
                        self.assertEqual(view["serial"], ref["serial"])
                        self.assertEqual(view["K"], ref["K"])
                        self.assertEqual(view["T_world_cam"], ref["T_world_cam"])
                        np.testing.assert_array_equal(rgb, pixels)
                finally:
                    for cap in caps.values():
                        cap.release()


if __name__ == "__main__":
    unittest.main()
