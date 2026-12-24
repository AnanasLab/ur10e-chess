from common import *
from physics import model
from scipy.spatial import ConvexHull
from scipy.optimize import minimize
out=Path(__file__).resolve().parent
c=cams['wrist'];old=np.linalg.inv(B)@c['T']
def cloud():
 m=model();d=mj.MjData(m)
 pts=[np.array([[x,y,0] for x in [-.21625,.21625] for y in [-.210,.210]])]
 ids=[m.body(s).id for s in initial()]
 for i in range(136):
  trace=np.load(W/f'latchCross{i:02}.npy',mmap_mode='r')
  for row in ([trace[0],trace[-1]] if not i else [trace[-1]]):
   d.qpos[:]=row;mj.mj_forward(m,d)
   for k in range(m.ngeom):
    if m.geom_bodyid[k] not in ids and 'clock' not in m.body(m.geom_bodyid[k]).name and m.body(m.geom_bodyid[k]).name!='rocker':continue
    center=m.geom_aabb[k,:3];size=m.geom_aabb[k,3:]
    corners=np.array(np.meshgrid(*[[-1,1]]*3)).reshape(3,-1).T*size+center
    pts.append(((corners@d.geom_xmat[k].reshape(3,3).T+d.geom_xpos[k])-B[:3,3])@B[:3,:3])
 p=np.vstack(pts)
 return p[ConvexHull(p).vertices]
def project(p,T,dist=True):
 q=(p-T[:3,3])@T[:3,:3]
 return cv2.projectPoints(q,np.zeros(3),np.zeros(3),np.array(c['K']),np.array(c['D']) if dist else None)[0][:,0]
def margin(p,T):
 u,v=project(p,T).T
 return np.array([u.min(),1280-u.max(),v.min(),720-v.max()])
def pose(x):
 T=old.copy();T[:3,3]=x[:3];T[:3,:3]=Rotation.from_euler('z',x[3]).as_matrix()@old[:3,:3]
 return T
def pitch(T):
 p=project(np.array([[0.,0,0],[a.PITCH[0],0,0],[0,a.PITCH[1],0]]),T)
 return np.linalg.norm(p[1:]-p[0],axis=1).mean()
if __name__=='__main__':
 p=cloud();print('bounds',p.min(0),p.max(0))
 print('old',margin(p,old),pitch(old))
 for z in [.62,.57,.52,.49]:
  x=minimize(lambda x:-min(margin(p,pose([*x[:2],z,x[2]]))),[.06,.02,-.14],method='Nelder-Mead',options=dict(maxiter=1200)).x
  T=pose([*x[:2],z,x[2]])
  print(z,x,margin(p,T),pitch(T))
  (out/f'pose{int(z*100)}.json').write_text(dump(T))
