import os
import unittest
from unittest.mock import Mock, patch
from pathlib import Path
import tempfile
import numpy as np
import chess
import play_real as play
from real_io import Link
import server_launcher


class ActiveGame(unittest.TestCase):
    def test_native_client_only_forwards_options(self):
        for opt in ("--observe", "--record"):
            with patch("sys.argv", ["play", opt, "--replay-6", "--speed", "10.5"]), \
                 patch.object(server_launcher.sys, "platform", "darwin"), \
                 patch.object(os, "execvp") as execute:
                server_launcher.main()
            args = execute.call_args.args[1]
            self.assertEqual(args[0], "ssh")
            self.assertIn("robot-lab", args)
            self.assertIn("--speed 10.5", args[-1])
            self.assertEqual("--play" in args[-1], opt != "--observe")
            self.assertIn(opt, args[-1])
            self.assertNotIn("scp", args[-1])

    def test_disputed_position_requests_new_angle(self):
        b = chess.Board()
        b.push_san("e4")
        expected = b.copy()
        expected.push_san("c5")
        d = dict(pieces={sq: dict(symbol=s) for sq,s in play.expected(expected).items()},
                 white_turn=True)
        invalid = dict(d, pieces=dict(d["pieces"]))
        invalid["pieces"].pop("c5")
        camera = Mock(side_effect=[invalid, d])
        observed, _ = play.read_position(Mock(play=True), ".", [], b, capture=camera)
        self.assertEqual(observed.fen(), expected.fen())
        self.assertEqual([x.kwargs["alternate"] for x in camera.call_args_list], [False, True])

    def test_no_invented_move_in_replay(self):
        b = chess.Board()
        b.push_san("e4")
        current = chess.Board()
        current.push_san("g3")
        d = dict(pieces={sq:dict(symbol=s) for sq,s in play.expected(current).items()},
                 white_turn=False)
        with self.assertRaises(ValueError):
            play.read_position(Mock(play=True), ".", [], chess.Board(), journal=b,
                               capture=Mock(return_value=d))

    def test_refine_both_knights_before_a_capture(self):
        poses = [dict(x=.01, y=.02, yaw=.7), dict(x=.04,y=.05,yaw=-1.3)]
        link=Mock()
        link.request.side_effect=[dict(knight=p) for p in poses]
        board={"b3":dict(symbol="N",x=.04,y=.05), "d4":dict(symbol="n",x=.01,y=.02)}
        d=dict(B=np.eye(4),pieces=board)
        actions=[(dict(symbol=board[s]["symbol"]), board,s,None,0) for s in ("d4","b3")]
        play.inspect_knights(link, actions, d)
        self.assertEqual([c.args[0] for c in link.request.call_args_list], ["knight","knight"])
        self.assertEqual(board["b3"]["yaw"],-1.3)
        self.assertEqual(board["d4"]["yaw"],.7)

    def test_unchanged_images_stay_on_the_server(self):
        link=Link.__new__(Link)
        link.request=Mock(return_value={"stamp":"1","scene":{"cameras":[],"B":np.eye(4),
                 "C":np.eye(4),"point":[0,0,0],"reserved":[],"free_masks":[]}})
        with tempfile.TemporaryDirectory() as d:
            play.snapshot(link,[],Path(d))
            self.assertTrue((Path(d)/"1.json").exists())
            self.assertEqual(len(list(Path(d).glob("*.jpg"))),0)

    def test_fragment_of_tall_piece_and_real_conflicts(self):
        import measure
        # A downward-facing metric camera. Place both hypotheses within d1.
        cam=dict(camera="wrist", K=np.eye(3), T_world_cam=np.diag([1.,-1.,-1.,1.]))
        cam["T_world_cam"][2,3]=1
        def piece(delta,s,quality):
            pt=np.array([-.04423/2+delta,.04454*3.5])
            probs=np.eye(12)[measure.SYMS.index(s)]*quality
            return dict(name=s,score=quality,probs=probs,points=[pt,pt,pt+[.01,0.]])
        for gap,s,merge in ((.020107,"P",True),(.020107,"p",False),(.031,"P",False)):
            with self.subTest(gap=gap,s=s):
                detections=[piece(-gap/2,s,.54),piece(gap/2,"Q",.99)]
                result=measure.fuse([(cam,detections)],np.eye(4))
                self.assertEqual(result["pieces"]["d1"]["symbol"],"Q")
                self.assertEqual(result["duplicates"],[] if merge else ["d1"])
                self.assertEqual(bool(result["merged"]),merge)
