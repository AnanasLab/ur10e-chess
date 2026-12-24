"""Latency from an undistorted 1280x720 RGB input and camera pose to a scalar angle."""
import time, json, hashlib
from model import *
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
data=np.load('old.npz')
parts=data['split']
report={}
groups=[]
for split in ('train','valid','test'):
    ids=np.flatnonzero(parts==split)
    names=[v.split('/')[-1] for v in data['name'][ids]]
    scenes={v.split('-')[0] for v in names}
    report[split]=dict(n=len(ids),unique_crops=len({digest(t) for t in data['x'][ids]}),unique_objects=len(set(names)),scenes=len(scenes))
    groups.append(scenes)
assert all(not groups[i]&groups[j] for i,j in [(0,1),(1,2),(0,2)])
cv.setNumThreads(1)
torch.set_num_threads(1)
K=[[651.44,0,639.84],[0,650.74,361.18],[0,0,1]]
T=np.diag([1.,-1.,-1.,1.]);T[2,3]=.371
cam=dict(T_world_cam=T,K=K)
rgb=np.zeros((720,1280,3),np.uint8)
model=Predictor('old.pt','cuda')
dt=[]
for i in range(250):
    rgb[305:417,584:696]=data['x'][i,:,:,None]
    t0=time.perf_counter()
    a=model(rgb,cam,np.eye(4),(0.,0.))
    dt.append((time.perf_counter()-t0)*1000)
report['latency']=dict(n=200,median=float(np.median(dt[50:])),p95=float(np.percentile(dt[50:],95)),name=torch.cuda.get_device_name())
print(json.dumps(report))
