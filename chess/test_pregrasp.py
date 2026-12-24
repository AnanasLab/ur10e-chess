import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import knight_close as close
import play_real as play


def crop(i):
    path = close.ROOT / "evidence/pregrasp" / f"{i}.png"
    return cv.imread(str(path))[:, :, ::-1].copy()


class Pregrasp(unittest.TestCase):
    def test_independent_heads_and_rotation(self):
        # Templates are from frames 1 and 8. The annotations below are from
        # two different approaches. Rotation checks include the muzzle sign.
        for frame, white, marked in [(3, True, 114.7), (10, False, -55.7)]:
            for turn in (0, 90, 180, 270):
                chip = np.rot90(crop(frame), turn // 90).copy()
                yaw, _, _ = close.axis(chip, white)
                error = (np.degrees(yaw) - marked - turn + 180) % 360 - 180
                self.assertLess(abs(error), 6)

    def test_missing_head(self):
        with self.assertRaises(ValueError):
            close.axis(np.zeros((240, 240, 3), np.uint8), True)

    def test_capture_is_not_reissued(self):
        link = Mock()
        img = base64.b64encode(cv.imencode(".png", crop(3))[1]).decode()
        link.request.side_effect = [
            dict(inspect=True, index=1, image=img, tcp=[0]*6, q=[0]*6),
            dict(state={}),
        ]
        captured = (None, {}, "d5", np.zeros(2), -.03)
        knight = dict(symbol="N", x=0., y=0., yaw=0.)
        remaining = ({}, {"f4": knight}, "f4", np.zeros(2), 0.)
        actions = [captured, remaining]
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(close, "head_view", return_value=crop(3)), \
             patch.object(play, "one", return_value=remaining), \
             patch.object(play, "plan_actions", return_value=([remaining], [])) as plan:
            play.execute_turn(link, actions, dict(B=np.eye(4)), Path(folder), white=True)
        self.assertEqual([x.args[0] for x in link.request.call_args_list], ["execute", "continue"])
        self.assertEqual(len(plan.call_args.kwargs["remainder"]), 1)
        self.assertEqual(actions[0], captured)
        self.assertAlmostEqual(np.degrees(actions[1][1]["f4"]["yaw"]), 118, delta=2)

    def test_bad_image_does_not_continue(self):
        link = Mock()
        img = base64.b64encode(cv.imencode(".png", np.zeros((240,240,3),np.uint8))[1]).decode()
        link.request.return_value = dict(inspect=True, index=0, image=img, tcp=close.HOME, q=[0]*6)
        action = ({}, {"g1":dict(symbol="N", x=0., y=0., yaw=0.)}, "g1", np.zeros(2), 0.)
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            play.execute_turn(link, [action], dict(B=np.eye(4)), Path(folder))
        self.assertEqual(link.request.call_count, 1)
