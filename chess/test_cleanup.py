import unittest, tempfile
from pathlib import Path
from unittest.mock import Mock, patch
import numpy as np
from live.table_depth import Heights
import real_clock, play_real
from test_real import Engine, End


class Cleanup(unittest.TestCase):
    def test_return_visibility(self):
        g = Heights(np.zeros(3), np.eye(3), np.array([0.15, 0.15, 0]))
        T = np.diag([1.0, -1.0, -1.0, 1.0])
        T[2, 3] = 1
        K = np.array([[400, 0, 100], [0, 400, 100], [0, 0, 1.0]])
        depth = np.ones((201, 201))
        depth[95:106, 95:106] = 0.90
        depth[95:106, 135:146] = 0
        g.carve(depth, K, T)
        g.finish()
        self.assertEqual(g.depth(np.array([[-0.10, 0, 0.06]])), 0)
        self.assertGreater(g.depth(np.array([[0, 0, 0.06]])), 0)
        self.assertGreater(g.depth(np.array([[0.10, 0, 0.06]])), 0)

    def test_replay_press_stays_at_pivot_height(self):
        import chess, replay11

        b = chess.Board()
        pieces = {s: dict(symbol=k) for s, k in play_real.expected(b).items()}
        C = np.eye(4)
        C[:3, :3] = [[0, -1, 0], [0.8, 0, -0.6], [0.6, 0, 0.8]]
        x, y, n = C[:3, :3].T
        pivot = np.array([0.24, -0.8, -0.09])
        for pressed, sign in (("left", 1), ("right", -1)):
            for tilt in (0.002, 0.004):
                corners = [pivot + 0.0014*n + end*(0.046*x + sign*tilt*n) + edge*0.014*y
                           for end in (1, -1) for edge in (1, -1)]
                d = dict(clock=dict(corners_world=corners), pressed=pressed,
                         C=C, pieces=pieces)
                point = replay11.measured(b, d)["point"]
                np.testing.assert_allclose(point, pivot + 0.0014*n + sign*0.028*x, atol=1e-12)

    def test_nearest_clock_button(self):
        corners = [[0, -0.8, 0]] * 2 + [[0, -0.7, 0]] * 2
        for reverse in (False, True):
            reading = dict(
                pressed="right", corners_world=corners[::-1] if reverse else corners
            )
            self.assertEqual(real_clock.white_to_move(reading), not reverse)

    def test_unreadable_does_not_commit_or_repeat(self):
        import chess

        d = dict(
            pressed="right",
            pieces={
                s: dict(symbol=k) for s, k in play_real.expected(chess.Board()).items()
            },
        )
        link = Mock()
        link.request.return_value = dict(rescan=True)
        with tempfile.TemporaryDirectory() as f, patch.object(
            play_real, "snapshot", side_effect=[d, End]
        ), patch.object(
            play_real, "plan_actions", return_value=([], [])
        ), self.assertRaises(
            End
        ):
            try:
                play_real.play(link, Engine(), Path(f), False)
            finally:
                self.assertFalse((Path(f) / "moves.txt").exists())
                link.request.assert_called_once_with("execute")

    def test_manual_release(self):
        from live.hand_state import manually_open
        g = dict(GTO=0, OBJ=0, COU=0, POS=148, PRE=148)
        self.assertTrue(manually_open(g, .05073))
        self.assertFalse(manually_open(g, .01758))
        self.assertFalse(manually_open(dict(g,OBJ=2), .05073))
        self.assertFalse(manually_open(dict(g,COU=1), .05073))

    def test_bishop_next_to_knight(self):
        import cv2
        from real_view import observe
        folder = Path(__file__).parent / "runs/real-20261210-175234"
        for stamp in ("1796914410125268000", "1796914486633770000"):
            pair = [cv2.imread(str(folder / f"{stamp}-{i}.jpg"))[:,:,::-1].copy() for i in (0,1)]
            d = observe(pair)
            self.assertEqual(d["pieces"]["g6"]["symbol"], "b")
            self.assertEqual(d["pieces"]["f6"]["symbol"], "n")
