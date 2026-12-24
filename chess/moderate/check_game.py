from verify import Review
from trial import *
from mod_link import Link
import contextlib,io
sim=Review(dict(pieces=initial(),stock=[]),True)
sim.carry=False
b=chess.Board();link=Link()
for i,move in enumerate(moves):
 d=load(W/f'latchCross{i:02}.json')
 assert not diff(b,d)
 with contextlib.redirect_stdout(io.StringIO()):
  actions,plans=pr.plan_actions(link,b,move,d)
 sim.grips=[]
 r=assess(sim,plans,b,move)
 edges=[e for p in plans for e in p['edges'] if 'dt' in e]
 gaps=[abs(g[3]-p['job']['width']*1000) for g,p in zip(sim.grips,plans)]
 print(dump(dict(i=i,move=b.san(move),ok=r['ok'],clock=r['clock_ok'],wrong=r['wrong'],contacts=r['contacts'],early=r['early'],sim_s=r['sim_s'],grips=sim.grips,gap_mm=gaps,peak_N=r['peak_N'],speed=max(e['peak_tcp'] for e in edges),acc=max(e['peak_accel'] for e in edges),joint=max(e['peak_joint_deg'] for e in edges))),flush=True)
 if not r['ok']:break
 b.push(move)
