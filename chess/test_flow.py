"""Regression cases for the recorded e4xd5 capture. No controller connection."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from live import flow
import table
from real_plan import audit,one

class Capture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder=Path(__file__).parent/'runs/real-20261210-175657'
        cls.d=json.loads((folder/'1796914655099545000.json').read_text())
        for k in ('B','C'):cls.d[k]=np.asarray(cls.d[k])
        cls.old=json.loads((folder/'1796914657070463000.plan').read_text())[0]

    def test_recorded_collision(self):
        with self.assertRaisesRegex(ValueError,'e8'):
            audit(self.old,self.d,self.d['pieces'],'d5')
        B=self.d['B']
        dst=(np.linalg.inv(B)@np.r_[self.old['job']['dst'],1])[:2]
        job,*_=one(self.d,self.d['pieces'],'d5',dst,-.03)
        self.assertGreaterEqual(job['high'],.107-1e-9)

    def test_both_colours_and_clock_sides(self):
        B=self.d['B']
        with patch('table.probe',return_value=lambda *a:True):
            for sign in (-1,1):
                board=B.copy()
                board[:3,:2]*=sign
                for side in (-1,1):
                    C=self.d['C'].copy()
                    C[:3,3]=board[:3,3]+side*.30*board[:3,0]
                    x,y=table.parking(board,C,[],'p',[0,0])
                    self.assertLess(x*side,0)
                    self.assertLess(y*sign,-.0133)
                    self.assertLess(abs(y),.197)

    def test_continuous_reference(self):
        edges=[]
        points=np.array([[0,0,0],[0,0,.1],[.2,0,.1],[.2,0,0]])
        for p,q in zip(points,points[1:]):
            xyz=np.linspace(p,q,61)
            edges.append(dict(xyz=xyz,q=np.c_[xyz,np.zeros_like(xyz)]))
        q,c=flow.reference(edges)
        np.testing.assert_allclose(q[[0,-1],:3],points[[0,-1]],atol=1e-12)
        v=np.linalg.norm(np.diff(q,axis=0),axis=1)/flow.DT
        self.assertTrue(np.all(v[c.astype(int)]>.01))
        self.assertLess(max(v[0],v[-1]),.0001)
        self.assertLess(flow.distance(q[:,:3],q[len(q)//2,:3]),1e-10)
        pre,body=flow.monitored(dict(q=q,dt=flow.DT),190,210)
        self.assertIn('FAIL_LOAD',pre)
        self.assertEqual(body.count('follow_sample('),len(q)-1+round(flow.SETTLE/flow.DT))
        self.assertEqual(flow.SERVO.count('t=0.002'),4)
