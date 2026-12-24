import unittest, sys, json
from pathlib import Path
import numpy as np

root = Path(__file__).parent
sys.path.insert(0, str(root / "variable/v2"))
from bounds import collision, plane, sample_clock
from locate_board import pose, L
from predict import decode


class Rounded(unittest.TestCase):
    def test_clock_faces_board_from_either_file(self):
        rng = np.random.default_rng(17)
        for yaw in (0, np.pi / 2, np.pi, -0.37):
            board = plane @ pose(0.08, -0.02, 0.03, yaw)
            for side in (-1, 1):
                clock = np.linalg.inv(board) @ sample_clock(board, rng, side)
                x, y, z = clock[:3, 3]
                self.assertAlmostEqual(z, -0.03)
                self.assertGreater(side * x, 0.21625)
                # The display faces local -Y. Its ray must hit the side edge.
                dx, dy = -clock[:2, 1]
                distance = (side * 0.21625 - x) / dx
                self.assertGreater(distance, 0)
                self.assertLess(abs(y + distance * dy), 0.210)

    def test_real_layout(self):
        self.assertIsNone(collision(np.array(L["board"]), np.array(L["clock"])))

    def test_corner_and_clock(self):
        B = np.array(L["board"])
        C = np.array(L["clock"])
        self.assertIsNotNone(collision(plane @ pose(0, 0, 0.03, np.pi / 4), C))
        self.assertIsNotNone(collision(B, plane @ pose(0, 0.35, 0, 0)))
        self.assertEqual(collision(B, B), "board/clock")

    def test_one_king_per_color(self):
        z = np.zeros((64, 17))
        z[:, 0] = 1
        z[0:2, 12] = 2
        self.assertEqual(len(decode(z)), 1)

    def test_original_clipped_corner(self):
        B = np.array(
            [
                [
                    0.3461687757252786,
                    -0.9381692508354212,
                    -0.0023739207582356876,
                    0.238489697402088,
                ],
                [
                    0.9379646709895355,
                    0.346037846531441,
                    0.021910836208957868,
                    -0.7419851813656408,
                ],
                [
                    -0.019734606364319465,
                    -0.009811501148525796,
                    0.9997571103807456,
                    -0.11328481835650067,
                ],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        C = np.array(
            [
                [
                    -0.16176207791334493,
                    -0.9868269324706284,
                    -0.0023739207582356876,
                    -0.18977113581925711,
                ],
                [
                    0.9865843883608373,
                    -0.16177502866418164,
                    0.021910836208957868,
                    -0.908093146833334,
                ],
                [
                    -0.022006244382662337,
                    0.0012022692346989501,
                    0.9997571103807456,
                    -0.14066856244123277,
                ],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        self.assertTrue(collision(B, C).startswith("board/"))

    def test_render_meshes(self):
        for k, h in zip("pnbrqk", [42.9, 55, 63, 48, 81, 96]):
            path = root / "variable/v2/metric" / (k + ".stl")
            v = (
                np.fromfile(path, offset=84, dtype="(4,3)f4,u2")["f0"][:, 1:].reshape(
                    -1, 3
                )
                * 1000
            )
            self.assertAlmostEqual(float(v[:, 2].min()), 0, places=3)
            self.assertAlmostEqual(float(v[:, 2].max()), h, places=3)
            self.assertTrue(np.isfinite(v).all())
            if k == "n":
                self.assertGreater(v[:, 0].max(), 17)
