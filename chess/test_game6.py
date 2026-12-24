import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import chess
import replay11
from real_io import Link


class GameSix(unittest.TestCase):
    def test_round_selection_and_full_replay_sequence(self):
        moves = replay11.game(6)
        self.assertEqual(len(replay11.game(11)), 136)
        board = chess.Board()
        frames = []
        sans = []
        for move in moves:
            self.assertIn(move, board.legal_moves)
            frames.append(dict(white_turn=board.turn))
            sans.append(board.san(move))
            board.push(move)
        frames.append(dict(white_turn=board.turn))
        self.assertEqual(len(sans), 50)
        self.assertEqual(sans[:2], ["e4", "c5"])
        self.assertEqual(sans[-1], "Qxc4")
        self.assertIn("O-O", sans)
        self.assertIn("O-O-O", sans)
        link = Mock()
        link.request.return_value = {}
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
             patch.object(replay11, "snapshot", side_effect=frames), \
             patch.object(replay11, "measured"), \
             patch.object(replay11, "plan_actions", return_value=([], [])) as plan:
            replay11.run(link, Path(folder), True, 6)
            self.assertEqual([c.args[2] for c in plan.call_args_list], moves)
            self.assertEqual(link.request.call_args.kwargs["data"]["fen"], board.fen())
            self.assertEqual(link.request.call_args.kwargs["data"]["ply"], 50)

    def test_station_receives_round(self):
        with patch("real_io.subprocess.Popen") as popen:
            Link(play=True, moderate=True, replay=6)
        command = popen.call_args.args[0][-1]
        self.assertIn("--replay-6", command)
        self.assertNotIn("--replay-11", command)
        self.assertEqual(popen.call_args.kwargs["env"]["CHESS_PROFILE"], "moderate")

    def test_move_budget_counts_completed_plies_from_resume(self):
        for start,count in [(0,1),(0,3),(3,2),(49,5)]:
            with self.subTest(start=start,count=count):
                line=replay11.game(6)
                seq=[]
                b=chess.Board()
                previous=b.copy()
                for i in range(len(line)+1):
                    if i>=start:seq.append((b.copy(),{}))
                    if i<len(line):b.push(line[i])
                link=Mock(active_views=True)
                def mock_run(*a,**kw):
                    return seq.pop(0)
                with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                     patch.object(replay11,"read_position",side_effect=mock_run), \
                     patch.object(replay11,"plan_actions",return_value=([],[])) as plan, \
                     patch.object(replay11,"execute_turn",return_value={}) as run, \
                     patch.object(replay11,"finish_session") as finish:
                    replay11.run(link,Path(folder),True,6,resume=bool(start),limit=count)
                    self.assertEqual([call.args[2] for call in plan.call_args_list],line[start:start+count])
                    self.assertEqual(run.call_count,min(50-start,count))
                    self.assertEqual(finish.call_count,int(start+count<=50))
                    self.assertEqual(link.request.call_args.kwargs["data"]["ply"],min(50,start+count))

    def test_discarded_plan_does_not_spend_a_move(self):
        link=Mock(active_views=True)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
             patch.object(replay11,"read_position",side_effect=lambda *a,**k:(chess.Board(),{})), \
             patch.object(replay11,"plan_actions",return_value=([],[])) as plan, \
             patch.object(replay11,"execute_turn",side_effect=[{"rescan":True},{}]), \
             patch.object(replay11,"finish_session") as finish:
            replay11.run(link,Path(folder),True,6,limit=1)
            self.assertEqual([call.args[2].uci() for call in plan.call_args_list],["e2e4","e2e4"])
            self.assertEqual(finish.call_args.args[2].ply(),1)

    def test_final_view_is_stationary(self):
        from play_real import finish_session
        b=chess.Board()
        b.push_san("e4")
        with tempfile.TemporaryDirectory() as folder:
            for turn in (False,True):
                link=Mock()
                scene=dict(white_turn=turn,pieces={chess.square_name(s):dict(symbol=p.symbol()) for s,p in b.piece_map().items()})
                link.request.return_value={"scene":scene}
                if turn:
                    with self.assertRaises(RuntimeError):finish_session(link,Path(folder),b)
                else:
                    finish_session(link,Path(folder),b)
                link.request.assert_called_once_with("result_frame")
