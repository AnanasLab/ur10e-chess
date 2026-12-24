"""Regression from the halted 23...Qxh3+ Cycles run. Only RGB is supplied."""

import unittest
from pathlib import Path
import cv2
import game, locate, templates, vision
from players import symbols


class Camera(unittest.TestCase):
    def test_king_conflict(self):
        path = Path(__file__).parent / "evidence/regression/view-046.png"
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        det = vision.detect_yolo(rgb, locate.initial(rgb), detail=True)
        templates.verify(rgb, det, game.register(det["corners"]), True)
        seen = symbols(det["pieces"])
        self.assertEqual(seen["h3"], "q")
        self.assertEqual(seen["h8"], "k")
        self.assertEqual(list(seen.values()).count("k"), 1)


if __name__ == "__main__":
    unittest.main()
