import sys,json,numpy as np
from g11planner import Plan
from basketball_policy.model import ik,inv
p=Plan()
delta=np.array(json.loads(input()))
p.home=delta@p.home
p.q=ik(p.home@inv(p.offset),p.q)
assert np.max(abs(p.tcp(p.q)-p.home))<.0001
print(json.dumps(dict(q=p.q.tolist(),tcp=p.home.tolist())),flush=True)
for line in sys.stdin:
 try:
  prev=None;out=[]
  for j in json.loads(line):
   prev=p.make(j,prev);out.append(prev)
  print(json.dumps(out,default=lambda v:v.tolist()),flush=True)
 except Exception as e: print(json.dumps(str(e)),flush=True)
