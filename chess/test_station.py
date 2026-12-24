import tempfile, unittest
from pathlib import Path
from unittest.mock import patch, Mock
import numpy as np
from live.speed import profile
import play_real as play
from test_real import Replay, Engine, End


class StationTests(unittest.TestCase):
    def test_numeric_speed_reaches_local_station(self):
        from real_io import Link
        with patch("real_io.subprocess.Popen") as popen:
            link = Link(play=True, speed=10.5, replay=6)
            link.connect()
            self.assertEqual(popen.call_count, 2)
            for call in popen.call_args_list:
                self.assertEqual(call.kwargs["env"]["CHESS_SPEED_CM_S"], "10.5")
                self.assertNotIn("ssh", call.args[0])
            for bad in (0, -1, 41, float("inf"), float("nan")):
                with self.assertRaises(ValueError):
                    Link(speed=bad)
            self.assertEqual(popen.call_count, 2)

    def test_speed_includes_clock_retraction(self):
        import os, subprocess, sys
        # A fresh interpreter loads the exact environment used by station.py.
        code = """
import numpy as np
from live import speed, clock_motion, flow
assert speed.TCP_LIMIT == 0.1
assert flow.COMMAND_SPEED == 0.094
edge = speed.profile(dict(phase='press', slope=1, start=np.zeros(6),
                          goal=np.array([0,0,-clock_motion.STROKE,0,0,0])))
prelude, body = clock_motion.script(edge)
assert 'v=0.05,' in prelude
assert 'v=0.094,' in body
assert edge['peak_tcp'] <= speed.TCP_LIMIT
"""
        subprocess.run([sys.executable, "-c", code], check=True,
                       cwd=Path(__file__).parent,
                       env=dict(os.environ, CHESS_PROFILE="standard", CHESS_SPEED_CM_S="10"))

    def test_wait_for_clock_without_images(self):
        from real_io import Link
        link = Link.__new__(Link)
        with patch.object(link, "request", return_value={"pressed": "left"}):
            self.assertEqual(link.frame(white_only=True), (None, False))
            self.assertIn("переключения", link.status)

    def test_vertical(self):
        for phase in ('lower','lift','place'):
            e = profile(dict(start=np.zeros(3),goal=np.array([0,0,.024]),slope=1,phase=phase))
            self.assertAlmostEqual(e['peak_tcp'],.12)
            self.assertAlmostEqual(e['seconds'],.4)

    def test_clock_stroke(self):
        from live.clock_motion import script
        e = profile(dict(start=np.zeros(6),goal=np.array([0,0,-.0745,0,0,0]),slope=1,phase='press'))
        pre, body = script(e)
        self.assertAlmostEqual(e['seconds'],2.278,places=3)
        self.assertEqual(pre.count('movel('),1)
        self.assertNotIn('sleep(',body)
        self.assertIn('v=0.05,r=0',pre)
        self.assertIn('peak < 6.0',body)
        self.assertLess(body.index('stopl('),body.index('movel('))

    def test_immediate_reply_uses_camera(self):
        import chess
        b = chess.Board()
        frames = []
        for move in (None,'d5'):
            if move:
                b.push_san("e4")
                b.push_san(move)
            frames.append(dict(pressed='right',pieces={s:dict(symbol=k) for s,k in play.expected(b).items()}))
        class Think:
            def play(self,board,limit):
                if board.piece_at(chess.D5):
                    self.fen = board.board_fen()
                    raise End
                return Engine().play(board,limit)
        engine = Think()
        link = Mock()
        result = ([({}, {}, 'e2', None, 0)], [])
        with tempfile.TemporaryDirectory() as f, patch.object(play,'snapshot',side_effect=frames), patch.object(play,'plan_actions',return_value=result), self.assertRaises(End):
            play.play(link,engine,Path(f),False)
        self.assertEqual(engine.fen,b.board_fen())
        link.request.assert_called_once_with("execute")

    def test_continuous_turn(self):
        import json
        for move in ("e4", "Nf3", "exd5"):
            plans = json.loads((Path(__file__).parent.parent / "real" / (move+"-chain.json")).read_text())
            edges = [e for p in plans for e in p["edges"]]
            self.assertEqual([e["phase"] for e in edges if e["phase"] in ("press","home")], ["press","home"])
            self.assertEqual(edges[-1]["phase"], "home")
            self.assertFalse({"approach", "button_ready"} & {e["phase"] for e in edges})
            self.assertEqual([e["phase"] for e in plans[-1]["edges"]], ["high","press","home"])
            for prev, cur in zip(plans,plans[1:]):
                self.assertEqual(prev["edges"][-1]["phase"], "withdraw")
                self.assertEqual(prev["job"]["open"],cur["initial_gap"])
                np.testing.assert_allclose(prev["edges"][-1]["q"][-1],cur["edges"][0]["q"][0])
            np.testing.assert_allclose(edges[0]["q"][0],edges[-1]["q"][-1],atol=.001)

    def test_startup_uses_encoders_without_game_history(self):
        for overview in (False, True):
            link = Mock()
            link.request.side_effect = [dict(overview=overview),dict(moved=True)]
            self.assertTrue(play.startup(link,True))
            ops = [call.args[0] for call in link.request.call_args_list]
            self.assertEqual(ops, ['pose'] if overview else ['pose','return_overview'])

    def test_local_pipe_failure_cannot_create_new_session(self):
        from real_io import Link, Disconnected
        link = Link.__new__(Link)
        link.p = Mock()
        link.p.stdout.readline.return_value = '{"ima'
        with patch.object(link, "connect") as connect, self.assertRaises(Disconnected):
            link.frame(True)
        connect.assert_not_called()

    def test_never_retry_motion(self):
        from real_io import Link, Disconnected
        for op in ('execute','return_overview'):
            link = Link.__new__(Link)
            link.p = Mock()
            link.p.stdout.readline.return_value = ''
            link.p.returncode = 255
            with patch.object(link,'connect') as connect, self.assertRaises(Disconnected):
                link.request(op)
            connect.assert_not_called()
