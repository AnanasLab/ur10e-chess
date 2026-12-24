"""Replay the three real camera pairs without connecting to any motor."""

import base64, unittest, tempfile, json
from unittest.mock import patch
from pathlib import Path
import cv2, chess
import play_real as play
from real_view import observe, position
from real_plan import audit

ROOT = Path(__file__).parent


def images(tag):
    return [
        cv2.imread(str(ROOT.parent / "real" / f"{tag}{i}.png"))[:, :, ::-1].copy()
        for i in (2, 3)
    ]


class ShiftedBoard(unittest.TestCase):
    def test_reflection_and_changed_viewpoint(self):
        folder = ROOT / "evidence" / "shifted-board"
        pair = [
            cv2.cvtColor(cv2.imread(str(folder / f"{name}.png")), cv2.COLOR_BGR2RGB)
            for name in ("wrist", "shoulder_down")
        ]
        seen = observe(pair)
        self.assertEqual(position(seen).board_fen(), chess.Board().board_fen())
        self.assertTrue(seen["white_turn"])


class End(Exception):
    pass


class Replay:
    def __init__(self, tags):
        self.tags = iter(tags)
        self.ops = []

    def frame(self, white_only=False):
        tag = next(self.tags, None)
        if tag is None:
            raise End
        pair = images(tag)
        d = observe(pair)
        if white_only and not d["white_turn"]:
            self.status = "Жду переключения часов"
            return None, False
        d.update(cameras=[dict(camera=k) for k in ("wrist", "shoulder_down")], free_masks=[])
        jpegs = [base64.b64encode(cv2.imencode(".jpg", im[:, :, ::-1])[1]).decode()
                 for im in pair]
        return dict(scene=d, images=jpegs), True

    def request(self, op, **kw):
        if op == "plan":
            kind = kw["job"]["kind"]
            self.ops.append(kind)
            chain = json.loads((ROOT.parent / "real/e4-chain.json").read_text())
            return {"plan": chain[int(kind == "press")]}
        assert op == "execute"
        self.ops.append(op)


class Engine:
    def play(self, b, limit):
        return type("Choice", (), dict(move=b.parse_san("e4")))()


class TestReal(unittest.TestCase):
    def test_switch(self):
        l = Replay(["before", "after", "after"])
        with tempfile.TemporaryDirectory() as f, self.assertRaises(End):
            play.play(l, Engine(), Path(f), False)
        self.assertEqual(l.ops, ["transfer", "press", "execute"])

    def test_failed_button(self):
        l = Replay(["before", "mid"])
        with (
            tempfile.TemporaryDirectory() as f,
            self.assertRaisesRegex(RuntimeError, "Часы не переключились"),
        ):
            play.play(l, Engine(), Path(f), False)

    def test_wait(self):
        l = Replay(["after", "after"])
        with tempfile.TemporaryDirectory() as f, self.assertRaises(End):
            play.play(l, Engine(), Path(f), False)
        self.assertEqual(l.ops, [])


if __name__ == "__main__":
    unittest.main()
