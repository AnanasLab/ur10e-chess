"""Regression for the shared pregrasp path. These tests have no live device access."""
import unittest
from unittest.mock import Mock
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import envelopes
import grasp_angles
import real_plan
from scene import local, world

sys.path.insert(0,str(Path(__file__).resolve().parent/'perception3'))
from turn_view import knight_measurement


class KnightAxis(unittest.TestCase):
    def setUp(self):
        self.board=local(.21,-.74,.116,.71)
        self.C=self.board @ np.diag([1.,-1.,-1.,1.])
        self.C[:3,3]+=[0,0,.371]
        self.cam=dict(T_world_cam=self.C,K=np.array([[650,0,640],[0,650,360],[0,0,1.]]))
        self.img=np.zeros((720,1280,3),np.uint8)
        self.xy=np.array([.002,.0008])
        self.net=Mock()
        self.net.knight.return_value=[dict(points=[[681,360]]),dict(points=[[641,362]])]
        self.net.knight_axis.return_value=-.63

    def test_axis_crop_uses_overview_and_pick_uses_close_view(self):
        pose=knight_measurement(self.net,self.cam,self.img,self.board,self.xy)
        self.net.knight_axis.assert_called_once_with(self.img,self.cam,self.board,self.xy)
        self.assertAlmostEqual(pose['yaw'],-.63)
        np.testing.assert_allclose([pose['x'],pose['y']],np.array([1,-2])*.371/650,atol=1.e-12)

    def test_axis_not_inferred_for_missing_or_wrong_object(self):
        for detections in ([],[dict(points=[[700,360]])]):
            self.net.knight.return_value=detections
            with self.assertRaises(ValueError):
                knight_measurement(self.net,self.cam,self.img,self.board,self.xy)
        self.net.knight_axis.assert_not_called()

    def test_board_capture_and_table_return_are_centered(self):
        for piece in ('N','n'):
            for z0,z1 in ((0.,0.),(0.,-.030),(-.030,0.)):
                for theta in (-1.35,0.,.75,np.pi/2):
                    for angle in [theta,theta+np.pi]:
                        obs={'s':dict(symbol=piece,x=.066,y=.075,yaw=angle,z=z0)}
                        dst=np.array([-.021,.122])
                        action=real_plan.one(dict(B=self.board),obs,'s',dst,z1)
                        for rot in (0.,-90.,45.,165.):
                            j=grasp_angles.turned(action,self.board,-15.,rot)[0]
                            np.testing.assert_allclose(j['src'],world(self.board,[.066,.075,z0]))
                            np.testing.assert_allclose(j['dst'],world(self.board,[*dst,z1]))
                            self.assertEqual(j['yaw'],angle)

    def test_knight_collision_shape_covers_both_ends(self):
        for lo,hi,r,hull in envelopes.bands('n'):
            dist=cKDTree(hull).query(hull*[-1.,-1.,1.])[0]
            self.assertLess(dist.max(),1.e-7,(lo,hi))


if __name__=='__main__':unittest.main()
