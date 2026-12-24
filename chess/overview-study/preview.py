from test_pose import *
from continuous import Render
import base64
m=model();data=mj.MjData(m);camera=Render()
for i,n in [(0,0),(135,-1)]:
 data.qpos[:]=np.load(W/f'latchCross{i:02}.npy')[n];mj.mj_forward(m,data)
 items=[]
 for s,k in initial().items():
  b=data.body(s);t=np.eye(4);t[:3,:3]=b.xmat.reshape(3,3);t[:3,3]=b.xpos
  items.append(dict(symbol=k['symbol'],T=t))
 j=next(jobs('overview'+str(i),items,float(data.joint('clock_tilt').qpos[0])))
 j['T_world_cam']=j['T_world_wrist']=B@T
 print(dump(j),file=camera.p.stdin,flush=True)
 (out/f'lower{i}.jpg').write_bytes(base64.b64decode(camera.p.stdout.readline()))
