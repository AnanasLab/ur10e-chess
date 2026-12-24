from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import chess
import cv2
import numpy as np
import real_clock
import real_view
import replay11

ROOT = Path(__file__).parent


class KnightClock(unittest.TestCase):
    def test_recorded_knight(self):
        folder = ROOT / "runs/real-20261211-000536"
        pair = [cv2.imread(str(folder / f"1796936747408563000-{i}.jpg"))[:, :, ::-1].copy()
                for i in range(2)]
        seen = real_view.observe(pair)
        self.assertTrue(seen["white_turn"])
        # Approximate stereo direction from manually marked ears and muzzle.
        self.assertAlmostEqual(np.degrees(seen["pieces"]["g1"]["yaw"]), 114, delta=6)

    def test_recorded_opposite_button(self):
        folder = ROOT / "evidence/knight-clock"
        pair = [cv2.imread(str(folder / f"{s}.png"))[:, :, ::-1].copy()
                for s in ("wrist", "shoulder_down")]
        reading = real_view.clock(pair)
        self.assertIn(reading["pressed"], ("left", "right"))
        self.assertFalse(real_clock.white_to_move(reading))

    def test_flat_or_conflicting_edges(self):
        corners = [[0, -.8, 0]] * 2 + [[0, -.7, 0]] * 2
        for slopes in [((0, 0), (.1, .2)), ((3, -3), (4, -4)), ((4, 4), (-4, -4))]:
            rows = [dict(corners_world=corners, edge_delta_mm=s) for s in slopes]
            self.assertEqual(real_clock.consensus(rows)["pressed"], "unknown")

    def test_rescan_replans_same_ply(self):
        link = Mock()
        executed = []
        def request(op, **kw):
            if op == "execute":
                executed.append(kw["white"])
                return dict(rescan=len(executed) == 1)
            return {}
        link.request.side_effect = request
        move = chess.Move.from_uci("g1f3")
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(replay11, "game", return_value=[move]), \
             patch.object(replay11, "snapshot", side_effect=[
                 dict(white_turn=True), dict(white_turn=True), dict(white_turn=False)
             ]) as snapshot, patch.object(replay11, "measured"), \
             patch.object(replay11, "plan_actions", return_value=([], [])) as plan:
            replay11.run(link, Path(folder), True)
            self.assertEqual(snapshot.call_count, 3)
            self.assertEqual(plan.call_count, 2)
            self.assertEqual(executed, [True, True])
            self.assertEqual(len((Path(folder) / "moves.txt").read_text().splitlines()), 1)
