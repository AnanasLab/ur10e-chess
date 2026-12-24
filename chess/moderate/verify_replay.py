"""Replan from archived camera measurements. Continuous physics, no arm commands."""
from verify import Review
from trial import *
from mod_link import Link
import contextlib,io,replay11,real_clock
sim=Review(dict(pieces=initial(),stock=[]),True)
sim.carry=False
b=chess.Board();link=Link()
reserved=[]
for i,move in enumerate(replay11.game()):
 raw=load(W/f'latchCross{i:02}.json')
 assert real_clock.white_to_move(raw['clock'])==b.turn
 raw['reserved']=reserved
 d=replay11.measured(b,raw)
 with contextlib.redirect_stdout(io.StringIO()):
  actions,plans=pr.plan_actions(link,b,move,d)
 sim.grips=[]
 r=assess(sim,plans,b,move)
 edges=[e for p in plans for e in p['edges'] if 'dt' in e]
 gaps=[abs(g[3]-p['job']['width']*1000) for g,p in zip(sim.grips,plans)]
 print(dump(dict(i=i,move=b.san(move),ok=r['ok'],clock=r['clock_ok'],wrong=r['wrong'],contacts=r['contacts'],early=r['early'],sim_s=r['sim_s'],grips=sim.grips,gap_mm=gaps,peak_N=r['peak_N'],speed=max(e['peak_tcp'] for e in edges),acc=max(e['peak_accel'] for e in edges),joint=max(e['peak_joint_deg'] for e in edges))),flush=True)
 assert r['ok'] and max(gaps)<5.5 and all(g[2]==0 for g in sim.grips)
 assert all(e['peak_tcp']<=.376 and e['peak_accel']<=1.0 and e['peak_joint_deg']<=45 for e in edges)
 for _,seen,s,dst,z in actions:replay11.remember(reserved,seen,s,dst,z)
 b.push(move)
