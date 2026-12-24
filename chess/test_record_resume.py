import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import chess
import numpy as np
import replay11

with patch.object(sys, "path", [str(Path(__file__).parent / "live"), *sys.path]):
    from recording import Recording


class RecordResume(unittest.TestCase):
    def test_knight_view_in_video_journal(self):
        recording = Recording.__new__(Recording)
        recording.events = io.StringIO()
        recording.start = 0.
        q = np.arange(6, dtype=np.float64)
        recording.log("knight_view", index=np.int64(0), tcp=q / 10, q=q)
        row = json.loads(recording.events.getvalue())
        self.assertEqual(row["q"], q.tolist())
        self.assertEqual(row["tcp"], (q / 10).tolist())
        self.assertEqual(row["index"], 0)

    def test_resume_before_knight(self):
        moves = replay11.game(6)
        b = chess.Board()
        for m in moves[:2]:
            b.push(m)
        raw = dict(white_turn=True, pieces={
            s: dict(symbol=k) for s,k in replay11.expected(b).items()
        })
        found = replay11.resume_board(moves, raw)
        self.assertEqual(found.move_stack, b.move_stack)
        self.assertEqual(found.san(moves[found.ply()]), "Nf3")
        with self.assertRaises(RuntimeError):
            replay11.resume_board(moves, dict(raw, white_turn=False))

    def test_ambiguous_repeat(self):
        b = chess.Board()
        raw = dict(white_turn=True, pieces={
            s: dict(symbol=k) for s,k in replay11.expected(b).items()
        })
        moves = []
        for s in ["Nf3", "Nf6", "Ng1", "Ng8"]:
            moves.append(b.push_san(s))
        with self.assertRaises(RuntimeError):
            replay11.resume_board(moves, raw)
