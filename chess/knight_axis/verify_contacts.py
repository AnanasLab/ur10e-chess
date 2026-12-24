"""Isolated PhysX transfers with the archived plan, centre from the earlier overview,
and annotated heading for initial ground truth. An independent reset per trial."""
from game_isaac import Config, Kit, Sim, model, dump
import sys, contextlib, json
from pathlib import Path
import numpy as np
from verify_play import logged, archive

def replay(sim,s,theta):
    folder,stamp,_=logged(s)
    d=json.loads((folder/(stamp+'.json')).read_text())
    plan=json.loads((root/(s['id']+'.plan')).read_text())[s['idx']]
    job=plan['job'];assert job['symbol'].lower()=='n'
    B=np.array(d['B'])
    knight=dict(symbol=job['symbol'],x=s['xy'][0],y=s['xy'][1],yaw=np.deg2rad(theta))
    sim.objects=model.objects(sim.cfg,dict(board=B,clock=d['C'],pieces={'g1':knight},clock_pressed=d['pressed']))
    lower=next(e for e in plan['edges'] if e['phase']=='lower')
    place=next(e for e in plan['edges'] if e['phase']=='place')
    path=np.array(lower['q'])
    z=(np.linalg.inv(B)@model.fk(path,job['open'])['left_inner_finger_pad'])[:,2,3]
    begin=np.flatnonzero(z>z[-1]+.050)[-1]
    entry=dict(lower,q=path[begin:],seconds=lower['seconds']-begin*lower['dt'])
    sim.pre=job['open'];sim.q=path[begin]
    sim.phys_s=sim.tick=0
    sim.episode=[];sim.moves=[];sim.bad_contacts=set()
    sim.links=model.last(model.fk(sim.q,sim.pre))
    sim.truth=sim.backend.reset(sim.objects, sim.links)
    def pause():
        sim.frames(np.tile(sim.q,(sim.hz//4,1)),sim.pre)
        return np.linalg.solve(B,sim.truth["objects"]["piece_g1"]["pose"])
    init=pause()
    sim.motion(entry)
    sim.jaw(job['close'],True)
    sim.motion(place)
    sim.jaw(job['open'])
    end=pause()
    i=list(sim.truth["objects"]).index("piece_g1")
    trace=np.linalg.inv(B)@np.array(sim.episode)[:,7:].reshape(len(sim.episode),-1,4,4)[:,i]
    peak=float((trace[:,2,3].max()-init[2,3])*1000)
    target=np.linalg.solve(B,np.r_[job['dst'],1])[:3]
    delta=float(np.linalg.norm(end[:2,3]-target[:2])*1000)
    centre=np.linalg.solve(B,np.r_[job['src'],1])[:2]
    return dict(id=s['id'],from_square=s['square'],move=s['san'],lift_mm=peak,
            initial_centre_delta_mm=float(np.linalg.norm(centre-init[:2,3])*1000),
            placement_error_mm=delta,up=float(end[2,2]),z_error_mm=float((end[2,3]-target[2])*1000))

if __name__=='__main__':
    root=Path(sys.argv[1])
    refs={s['id']:s['ref'] for s in json.loads(Path(sys.argv[2]).read_text()) if s['group']=='game' and s['mode']=='view'}
    sim=Sim.__new__(Sim)
    sim.hz=480;sim.cfg=Config(engine='isaac',chess=True,quality='studio',led=True,physics_hz=sim.hz)
    with contextlib.closing(Kit(sim.cfg)) as backend,(root/'contact-check.jsonl').open('x') as out:
        sim.backend=backend
        for s in json.loads((archive/'samples.json').read_text()):
            if s['id'] not in refs:continue
            rec=replay(sim,s,refs[s['id']])
            print(dump(rec),file=out,flush=True)
            print(dump(rec),flush=True)
