import unittest
from unittest.mock import patch
from players import *
from scene import B, C
from motion import clearance


def observation(b):
    return dict(
        pressed="right" if b.turn else "left",
        stock=[],
        pieces={
            s: dict(symbol=k, x=xy(s)[0], y=xy(s)[1], yaw=0.0)
            for s, k in expected(b).items()
        },
    )


class Rules(unittest.TestCase):
    def test_wait(self):
        b = chess.Board()
        black = Player(False, b.fen())
        d = observation(b)
        for _ in range(10):
            self.assertFalse(black.poll(d))
        self.assertFalse(black.poll(dict(d, pressed="unknown")))
        b.push_san("e4")
        self.assertTrue(black.poll(observation(b)))
        self.assertEqual(black.board.fen(en_passant="fen"), b.fen(en_passant="fen"))

    def test_mismatch(self):
        b = chess.Board()
        p = Player(False, b.fen())
        d = observation(b)
        d["pressed"] = "left"
        self.assertFalse(p.poll(d))
        d["pieces"].pop("e1")
        with self.assertRaises(ValueError):
            p.poll(d)

    def test_promotion(self):
        for color, fen, move in [
            (True, "7k/P7/8/8/8/8/8/7K w - - 0 1", "a7a8"),
            (False, "7k/8/8/8/8/8/p7/7K b - - 0 1", "a2a1"),
        ]:
            for k in "qrbn":
                b = chess.Board(fen)
                m = b.parse_uci(move + k)
                d = observation(b)
                d["stock"] = [
                    dict(symbol=k if color else k.upper(), x=0.28, y=0, z=-0.03, yaw=0)
                ]
                with self.assertRaises(MissingPromotion):
                    tasks(b, m, d, B, C)
                d["stock"].append(
                    dict(d["stock"][0], symbol=k.upper() if color else k, y=0.07)
                )
                with patch("table.parking", return_value=np.array([0.3, -0.08])):
                    actions = tasks(b, m, d, B, C)
                self.assertEqual([x[1] for x in actions], [move[:2], "table1"])

    def test_castle(self):
        b = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        for san, rook in [("O-O", "h1"), ("O-O-O", "a1")]:
            self.assertEqual(
                [x[1] for x in tasks(b, b.parse_san(san), observation(b), B, C)],
                ["e1", rook],
            )

    def test_castle_with_inward_rook(self):
        b = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")
        d = observation(b)
        d["pieces"]["h8"]["x"] -= .008
        king, rook = tasks(b, b.parse_san("O-O"), d, B, C)
        np.testing.assert_allclose(king[2], xy("g8") - [.004, 0])
        np.testing.assert_allclose(rook[2], xy("f8"))
        self.assertAlmostEqual(rook[0]["g8"]["x"], king[2][0])

    def test_ep(self):
        b = chess.Board()
        for s in "e4 a6 e5 d5".split():
            b.push_san(s)
        with patch("table.parking", return_value=np.array([0.29, 0])):
            self.assertEqual(
                [x[1] for x in tasks(b, b.parse_san("exd6"), observation(b), B, C)],
                ["d5", "e5"],
            )

    def test_height(self):
        p = dict(symbol="k", x=xy("e2")[0], y=xy("e2")[1])
        self.assertAlmostEqual(clearance(xy("d1"), xy("f2"), "n", {"e2": p})[0], 0.094)
        self.assertAlmostEqual(clearance(xy("a1"), xy("a2"), "p", {"e2": p})[0], 0.010)


class Reservations(unittest.TestCase):
    def test_unseen_stock_is_only_an_obstacle(self):
        b = chess.Board("3r4/P6k/8/8/3Q4/8/8/7K b - - 0 1")
        d = observation(b)
        saved = dict(symbol="Q", x=0.27, y=0.03, z=-0.03)
        d["reserved"] = [saved]
        with patch("table.parking", return_value=np.array([0.3, -0.08])) as find:
            tasks(b, b.parse_san("Rxd4"), d, B, C)
            self.assertIn(saved, find.call_args.args[2])
        b.push_san("Rxd4")
        d = observation(b)
        d["reserved"] = [saved]
        with self.assertRaises(MissingPromotion):
            tasks(b, b.parse_san("a8=Q"), d, B, C)


if __name__ == "__main__":
    unittest.main()
