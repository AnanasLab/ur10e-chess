from pathlib import Path
import cv2 as cv,numpy as np,csv,json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
D=ROOT.parent/'chess-design'/'knight-audit'
rows=json.load(open(D/'samples.json'))
marks={s['id']:np.array(list(map(float,list(s.values())[1:]))).reshape((3,2,2)) for s in csv.DictReader(open(HERE/'marks.csv'))}
cam=json.load(open(ROOT/'live/cameras.json'))['wrist']
K,dist=np.array(cam['K']),np.array(cam['D'])
def wrap(a,period=180):
    return (np.asarray(a)+period/2)%period-period/2
def ray(s,p,t='T',h=.048):
    M=np.linalg.solve(s['B'],s[t])
    uv=cv.undistortPoints(np.asarray(p,dtype=float).reshape(-1,1,2),K,dist).reshape(-1,2)
    rays=np.c_[uv,np.ones(len(uv))]@M[:3,:3].T
    return (M[:3,3]+rays*((np.asarray(h)-M[2,3])/rays[:,2])[:,None])[:,:2]
def arg(p):
    u,v=p[1]-p[0]
    return np.degrees(np.arctan2(v,u))
def labels(s):
    mark=marks[s['id']]
    return [mark[0]/5+[599.5,319.5],mark[1]/3+[604.5,529.5],mark[2]/3+[604.5,529.5]]
def refs(s):
    return np.array([arg(ray(s,p,t)) for p,t in zip(labels(s),('T','Tclose','Theld'))])
if __name__=='__main__':
 print('id ref det err grasp planErr close held change')
 for s in rows:
    if 'job' not in s:continue
    a,b,c=refs(s)
    z=np.degrees(s['view']['yaw']);g=s['axis']
    print(s['id'],np.round([a,z,wrap(z-a),g,wrap(g-a),wrap(g-b),wrap(g-c),wrap(c-b)],1))
