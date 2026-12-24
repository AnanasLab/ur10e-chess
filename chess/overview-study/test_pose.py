from field import *
from trial import *
import subprocess,copy,grasp_angles
T=pose([.105,.01,.53,-.14])
delta=B@T@np.linalg.inv(B@old)
if __name__=='__main__':
 p=subprocess.Popen(['ssh','-T','robot-lab','cd ~/basketball; source env.sh; export PYTHONPATH=$PWD:/tmp/chess-flow-check:$PYTHONPATH; cd /tmp/chess-flow-check; ~/ruka/venv/bin/python -u /tmp/chess-overview-test.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
 def ask(x):
  print(dump(x),file=p.stdin,flush=True)
  return json.loads(p.stdout.readline())
 h=ask(delta);print(dump(dict(**h,margin=margin(cloud(),T),pitch=pitch(T),camera=T)),flush=True)
 for i in [0,8,18,28,35,43,54,67,81,98,110,135]:
  tag=f'latchCross{i:02}';d=load(W/(tag+'.json'))
  oldplan=json.loads((W/(tag+'.plan')).read_text())
  plans=ask([j['job'] for j in oldplan])
  try:
   if isinstance(plans,str):raise ValueError(plans)
   actions=list(pr.transfers(pr.position(d),moves[i],d))
   for n,(plan,act) in enumerate(zip(plans,actions)):
    act[0].update(plan['job'])
    grasp_angles.propagate(act,actions[n+1:])
    pr.audit(plan,d,act[1],act[2])
   pr.audit(plans[-1],d,pr.after_placement(actions[-1]))
   def times(ps):return [ps[0]['edges'][0]['seconds'],ps[-1]['edges'][-1]['seconds']]
   print(dump(dict(i=i,old=times(oldplan),new=times(plans),saved=sum(times(oldplan))-sum(times(plans)))),flush=True)
  except Exception as e:print(dump(dict(i=i,error=str(e))),flush=True)
