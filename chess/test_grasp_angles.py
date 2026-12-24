import unittest
from unittest.mock import patch
import numpy as np
from scene import local, world
import grasp_angles as ga
from real_plan import one
from play_real import after_placement


class IndependentAngles(unittest.TestCase):
    def setUp(self):
        self.B = local(0.2, -0.4, 0.15, 0.73)
        self.dst = np.array([0.09, 0.08])

    def action(self, k):
        seen = {"d3": dict(symbol=k, x=0.01, y=0.02, yaw=0.4)}
        return one(dict(B=self.B), seen, "d3", self.dst, 0.0)

    def test_knight_base_and_following_obstacle(self):
        action = self.action("N")
        for turn in [-110, -45, 0, 55, 90]:
            rotated = ga.turned(action, self.B, -15, turn)
            yaw = 0.4 + np.deg2rad(turn)
            j = rotated[0]
            np.testing.assert_allclose(j["dst"], world(self.B, [*self.dst, 0]))
            np.testing.assert_allclose(j["src"], world(self.B, [0.01, 0.02, 0.0]))
            self.assertAlmostEqual(after_placement(rotated)["placed"]["yaw"], yaw)
            obs = {"new0": dict(symbol="N", x=self.dst[0], y=self.dst[1])}
            ga.propagate(rotated, [(None, obs, None, None, None)])
            self.assertAlmostEqual(obs["new0"]["yaw"], yaw)

    @patch.object(ga, "Fit")
    def test_disjoint_axes(self, fit):
        for k in ["Q", "N"]:
            target = np.deg2rad(-35) if k == "Q" else (0.4 - np.pi / 2 + np.deg2rad(45))
            pick = np.deg2rad(-90) if k == "Q" else 0.4 - np.pi / 2
            fit.return_value.clear.side_effect = lambda pos, angle, drop: np.isclose(
                angle, target if drop else pick
            )
            j = next(ga.options(self.action(k), self.B))[0]
            self.assertAlmostEqual(j["turn_deg"], 55 if k == "Q" else 45)

    @patch.object(ga, "Fit")
    def test_open_space(self, fit):
        fit.return_value.clear.return_value = True
        for k in "PBRQK":
            j = next(ga.options(self.action(k), self.B))[0]
            self.assertEqual((j["axis_deg"], j["turn_deg"]), (0, 0))

    @patch.object(ga, "Fit")
    def test_knight_keeps_transverse_grip(self, fit):
        fit.return_value.clear.return_value = True
        action = self.action("N")
        opts = list(ga.options(action, self.B))
        self.assertTrue(all(abs(o[0]["axis_deg"]) <= 15 for o in opts))
        self.assertEqual(opts[0][0]["axis_deg"], 0)
        yaw = ga.placed(opts[0])["yaw"]
        self.assertLessEqual(abs(np.rad2deg(yaw) % 90 - 45), 7.5)
