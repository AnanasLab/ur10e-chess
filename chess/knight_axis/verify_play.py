"""Offline regression: archived images through play's worker, planner and full collision audit.

No controller, camera devices or motion commands. Run on Sorbonne with release paths on PYTHONPATH.
"""
import base64, contextlib, json, sys, traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np, cv2
import play_real as policy, replay11
import chess
from hardware import Plan, mid, fk
from multiview import OverviewPerception
from camera_rig import OVERVIEW
from active_view import camera_poses
from real_io import PlanRejected, Link

archive=Path.home()/'chess-play'/'knight-audit-1213'
runs=archive.parent/'runs'
out=Path(sys.argv[1])
out.mkdir(parents=True,exist_ok=True)
def dump(v):
    return json.dumps(v, default=lambda x:x.tolist(), ensure_ascii=False, allow_nan=False)
def logged(s):
    folder=runs/s['run']
    for line in (folder/'events.jsonl').open():
        r=json.loads(line)
        if r['event']=='view' and r['mode']=='scene': stamp=r['stamp']
        if r['event']=='view' and r['stamp']==s['stamp']:
            return folder,stamp,np.array(r['q'])
    raise LookupError(s['id'])

class Archived:
    play=True
    active_views=True
    grasp_options=staticmethod(Link.grasp_options)
    def __init__(self,net,s):
        self.net=net
        self.s=s
        self.folder,self.stamp,self.q=logged(s)
        self.planner=Plan()
        self.pending=[]
    def capture(self,_link,_folder,_reserved,prior=None,**kwargs):
        d=json.loads((self.folder/(self.stamp+'.json')).read_text())
        for key in ('B','C','point'):d[key]=np.asarray(d[key])
        d['placement_views']=[]
        for cam,encoded in d.pop('free_masks'):
            free=cv2.imdecode(np.frombuffer(base64.b64decode(encoded),np.uint8),0)
            d['placement_views'].append((cam,cv2.distanceTransform(free,cv2.DIST_L2,5)))
        return d
    def request(self,op,**kw):
        if op=='knight':
            s=self.s
            assert kw['square']==s['square'] and np.allclose(kw['xy'],s['xy'])
            im=cv2.imread(str(self.folder/(s['stamp']+'-0.jpg')))
            poses=camera_poses(self.q)
            assert np.allclose(poses['wrist'],s['T'])
            self.reply=self.net.observe([SimpleNamespace(i=OVERVIEW[0])],[im],poses=poses,
                           mode='knight',B=kw['B'],xy=kw['xy'])
            return self.reply
        if op!='plan':raise AssertionError(op)
        if not kw['append']:self.pending=[]
        try:
            p=self.planner.make(kw['job'],self.pending[-1] if self.pending else None,start_q=self.q)
        except ValueError as exc:
            raise PlanRejected(str(exc)) from exc
        self.pending.append(p)
        return json.loads(dump(dict(plan=p)))

def run(net,s):
    link=Archived(net,s)
    if not s['view']:
        reply=link.request('knight',square=s['square'],xy=s['xy'],B=s['B'])
        assert 'reason' in reply and 'knight' not in reply, reply
        return dict(occlusion=reply['reason'])
    b=chess.Board()
    moves=replay11.game(6)
    for m in moves[:s["ply"]-1]:b.push(m)
    prev=b.copy();prev.pop()
    observed,d=policy.read_position(link,out,[],prev,journal=b,capture=link.capture)
    m=moves[s["ply"]-1]
    actions,plans=policy.plan_actions(link,observed,m,d)
    (out/(s['id']+'.plan')).write_text(dump(plans))
    ix=next(i for i,act in enumerate(actions) if act[0]['symbol'].lower()=='n')
    assert ix==s['idx']
    a,pl=actions[ix],plans[ix]
    j=pl['job']; B=d['B']
    p=link.reply['knight']
    def local(q):return np.linalg.solve(B,np.r_[q,1.])[:2]
    true_src=np.array([p['x'],p['y']])
    def error(kind,target):
        point=local(j[kind])
        assert np.allclose(point,target,atol=1.e-10)
        phase='lower' if kind=='src' else 'place'
        q=next(e['q'][-1] for e in pl['edges'] if e['phase']==phase)
        tool=fk(np.asarray(q))[0]
        centre=local(tool[:3,3]+mid*tool[:3,0])
        return np.linalg.norm(centre-target)*1000
    assert j['yaw']==p['yaw']
    return dict(symbol=j['symbol'],axis_deg=np.rad2deg(j['yaw']),angle_adjustment_deg=j['axis_deg'],
                src_mm=error('src',true_src),dst_mm=error('dst',a[3]),position=true_src,
                steps=sum(len(e['q']) for plan in plans for e in plan['edges']))
def main():
    rows=json.loads((archive/'samples.json').read_text())
    with contextlib.closing(OverviewPerception()) as net,(out/'out.jsonl').open('w',buffering=1) as f:
        for s in rows:
            rec=dict(id=s['id'],move=s['san'],square=s['square'])
            try:rec.update(run(net,s))
            except Exception:
                traceback.print_exc()
                rec.update(error=traceback.format_exc())
            print(dump(rec),file=f);print(dump(rec),flush=True)
    records=[json.loads(line) for line in (out/'out.jsonl').read_text().splitlines()]
    assert len(records)==16 and not any('error' in r for r in records)
if __name__=='__main__':main()
