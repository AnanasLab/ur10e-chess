"""Offline-only integration test with byte streams, no external sockets."""
import io
import json
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
import driver
from rtde_state import HEADER, DATA, TYPES, Samples

OFFSET=np.array([0.,0.,.2405,0.,0.,0.])

def message(kind,body):
    return HEADER.pack(3+len(body),kind)+body

def status(us,running):
    body=struct.pack(">Q8B",us,1,1,1,0,0,running,0,7)
    sub=struct.pack(">IB",5+len(body),0)+body
    return struct.pack(">IB",5+len(sub),16)+sub

def output(us,q,v,running,problem=None):
    f=driver.fk(q)[0] @ driver.pose(OFFSET)
    tcp=np.r_[f[:3,3],Rotation.from_matrix(f[:3,:3]).as_rotvec()]
    offset=OFFSET.copy()
    if problem=="fk": tcp[0]+=.0012
    if problem=="offset": offset[2]+=.001
    if problem=="nan": tcp[2]=np.nan
    bits=4 if problem=="protective" else 1
    return message(b"U",DATA.pack(1,us/1e6,*q,*v,*tcp,*offset,7,3 if running else 1,bits))

class Fake:
    def __init__(self,data):
        self.data=io.BytesIO(data)
        self.sent=[]
    def __enter__(self):return self
    def __exit__(self,*exc):pass
    def makefile(self,_):return self.data
    def settimeout(self,_):pass
    def sendall(self,x):self.sent.append(x)

def run(edge,fault=None):
    q=edge['q']
    v=np.gradient(q,axis=0)/edge['dt']
    rt=message(b'V',b'\x01')+message(b'O',b'\x01'+TYPES)+message(b'S',b'\x01')
    rt+=output(1_000_000,q[0],np.zeros(6),False)
    primary=b''
    for j,i in enumerate(range(0,len(q)-1,12)):
        us=1_100_000+round(i*edge['dt']*1e6)
        primary+=status(us,True)
        if j==10 and fault=="disconnect":break
        # A queued sample predating the corresponding program status.
        rt+=output(us-18000,q[i],v[i],True,"fk")
        rt+=output(us+2000,q[i],v[i],True,fault if j==10 else None)
    us+=100_000
    text=b'\0'*10+b'BB1234567890_DONE'
    primary+=struct.pack(">IB",5+len(text),20)+text+status(us,False)
    if fault!='disconnect':
        rt+=output(us+2000,q[-1],np.zeros(6),False)
    wires={30004:Fake(rt),30012:Fake(status(1_000_000,False)),30011:Fake(primary),30002:Fake(b'')}
    events=[]
    unit=driver.Driver({"offset":OFFSET},lambda:None,lambda name,**kw:events.append((name,kw)))
    with patch.object(driver.socket,'create_connection',side_effect=AssertionError("network disabled")), \
         patch.object(driver,'connect',side_effect=wires.__getitem__), \
         patch.object(driver,'dash',return_value='stopped') as stop, \
         patch.object(driver.uuid,'uuid4',return_value=SimpleNamespace(hex='1234567890')):
        try:
            unit.command(q[0],"# mock",edge)
        finally:
            assert [x[2:3] for x in wires[30004].sent]==[b"V",b"O",b"S"]
            if fault:stop.assert_called_once_with("stop")
            else:stop.assert_not_called()
    assert len(events)>2 and all(r['source']=="rtde" and r["us"]-r["status_us"]==2000 for _,r in events)
    return len(events)

class Regression(unittest.TestCase):
    def test_motion(self):
        print("Synchronized samples",run(edge))

    def test_failures_stop(self):
        for fault,detail in [('fk','FK mismatch'),('offset','TCP offset changed'),
                             ('protective','UR state'),('nan','nonfinite telemetry'),
                             ('disconnect','RTDE disconnected')]:
            with self.subTest(fault=fault),self.assertRaisesRegex((ValueError,ConnectionError),detail):
                run(edge,fault)

    def test_original_mismatch_still_rejected(self):
        last=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()
              if '"event": "telemetry"' in line][-1]
        r={k:np.asarray(last[k]) for k in ('q','v','tcp','offset')}
        with self.assertRaisesRegex(ValueError,'FK mismatch'):
            driver.verify(r,None,OFFSET)

    def test_clock_mismatch(self):
        sample=output(2000000,edge['q'][0],np.zeros(6),False)
        with self.assertRaises(TimeoutError):
            Samples(io.BytesIO(sample),1).after(dict(us=1000000,normal=True,running=False))

if __name__=="__main__":
    folder=Path(sys.argv.pop(1))
    edge=json.loads((folder/'009.plan').read_text())[0]['edges'][0]
    for k in ('q','start','goal','xyz'):edge[k]=np.asarray(edge[k])
    unittest.main()
