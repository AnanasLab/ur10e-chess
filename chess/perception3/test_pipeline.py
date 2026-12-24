"""Numerical regressions independent of a GPU or physical arm."""
import unittest
import numpy as np,chess
from position import resolve,raw,SYMS
from measure import table_instances
from scenes import pose
from refiner import MixedImageBatches

def camera_scene(board):
    pieces={}
    for sq,sym in raw(board).items():
        ps=np.full(12,.001)
        ps[SYMS.index(sym)]=.989
        pieces[sq]=dict(probs=ps,symbol=sym)
    return dict(white_turn=board.turn,pieces=pieces,duplicates=[])

class Pipeline(unittest.TestCase):
    def test_camera_move_articulates_visual_meshes_at_their_joints(self):
        import robot_rig as rig
        q = rig.HOME + np.array([.12, .15, -.08, .27, -.2, .17])
        moved = rig.forward(q, pre=173)
        relative = {k: v @ np.linalg.inv(rig.SIM_HOME[k]) for k,v in moved.items()}
        target_camera = moved["tool0"] @ rig.BIND_INV["tool0"] @ rig.HOME_CAMERA
        for job in ({"link_world":moved}, {"link_delta":relative}, {"T_world_wrist":target_camera}):
            result = rig.mesh_deltas(job)
            np.testing.assert_allclose(result[rig.owner("base.001")], np.eye(4), atol=1e-9)
            np.testing.assert_allclose(result["tool0"] @ rig.HOME_CAMERA, target_camera, atol=1e-6)
            self.assertEqual(rig.owner("upperarm.006"), "upper_arm_link")
            self.assertEqual(rig.owner("robotiq_arg2f_140_inner_finger.001"), "right_inner_finger")
            if "T_world_wrist" not in job:
                pad = "right_inner_finger_pad"
                np.testing.assert_allclose(result[pad] @ rig.BIND[pad], moved[pad], atol=1e-9)
    def test_single_transition_with_static_class_error(self):
        prev=chess.Board();b=prev.copy();b.push_uci('e2e4')
        d=camera_scene(b);d['pieces']['b8'].update(symbol='r',probs=np.eye(12)[SYMS.index('r')])
        decision,_=resolve(d,prev)
        self.assertEqual(decision.fen(),b.fen())
    def test_no_imaginary_coordinates(self):
        prev=chess.Board();b=prev.copy();b.push_uci('e2e4')
        d=camera_scene(b);d['pieces'].pop('e4')
        self.assertIsNone(resolve(d,prev)[0])
        d['other_piece_view']={'pieces':camera_scene(b)['pieces'],'duplicates':[]}
        self.assertEqual(resolve(d,prev)[0].fen(),b.fen())
        self.assertIn('e4',d['pieces'])
    def test_promotion_ambiguity(self):
        prev=chess.Board('7k/P7/8/8/8/8/8/7K w - - 0 1');b=prev.copy();b.push_uci('a7a8q')
        d=camera_scene(b);d['pieces']['a8'].update(symbol='P',probs=np.full(12,1/12))
        self.assertIsNone(resolve(d,prev)[0])
    def test_measured_clock_solid(self):
        for yaw in [0,.7,2.5,-1.2]:
            B=pose(.15,-.13,.03,yaw);C=B@pose(.34,.05,-.03,-1.2)
            def observation(coord,C0,name,z):
                p=np.linalg.inv(B)@C0@[*coord,1]
                return dict(symbol=name,x=p[0],y=p[1],z=z)
            inside=observation([.011,.012,0],C,'N',-.03)
            outside=observation([.115,.025,0],C,'p',-.03)
            rim=observation([0,.208,0],B,'R',0)
            d=dict(B=B,C=C,stock=[inside,rim,outside],reserved=[])
            table_instances(d)
            self.assertEqual([x['symbol'] for x in d['stock']],['p'])
            self.assertEqual([x['symbol'] for x in d['reserved']],['R'])
            self.assertEqual(len(d['housing_overlaps']),1)
    def test_epoch_visits_every_object(self):
        class D:
            rows=[(i%11,0,None) for i in range(257)]
            def __len__(self):return len(self.rows)
        for size in [2,48,65]:
            batches=list(MixedImageBatches(D(),size))
            self.assertEqual(sorted(i for b in batches for i in b),list(range(257)))
            self.assertTrue(all(len(b)<=size for b in batches))
if __name__=='__main__':unittest.main()

