import json,sys,numpy as np,xml.etree.ElementTree as ET
from pathlib import Path
sys.path[:0]=['.','variable/v2']
import arm,assets,scene,bounds,overview_pose,mujoco as mj
old=Path('../../work/gallery')
dest=Path('../../work/inputs').resolve()
dest.mkdir(exist_ok=True)
cams=json.load(open('live/cameras.json'))
original={(j['scene'],j['view']):j for j in map(json.loads,(old/'all').read_text().splitlines())}
def model(B,C,pieces):
    root=ET.fromstring('<mujoco/>')
    arm.add_arm(root)
    assets.add_board(root,B)
    assets.add_clock(root,C)
    for i,p in enumerate(pieces):
        assets.add_piece(root,'p'+str(i),p['symbol'],np.array(p['T']))
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    return arm.Arm(m,mj.MjData(m),B[:3,2])
def projection(c,T,points):
    m=np.linalg.inv(c['T'])@T
    xyz=np.asarray(points)@m[:3,:3].T+m[:3,3]
    p=xyz@np.asarray(c['K']).T
    return p[:,:2]/p[:,2:]
jobs=[]
for i in range(1,16):
    j=original[i,'wrist']
    reserve=original[i,'reserve']
    rng=np.random.default_rng(20261211+i)
    B=np.array(j['T_world_board'])
    choices=[]
    for _ in range(350):
        C=bounds.sample_clock(B,rng)
        if bounds.collision(B,C):continue
        rect=bounds.rect(C,.086,.064)
        if bounds.overlaps(rect,bounds.rect(np.array(reserve['obstacle']),.049,.049)):continue
        if any(bounds.overlaps(rect,bounds.rect(np.array(p['T']),.020,.020)) for p in j['pieces']+reserve['pieces'] if not p['square']):continue
        uv=projection(cams['wrist'],C,[[x,y,z] for x in [-.07,.07] for y in [-.0465,.0465] for z in [0,.054]])
        if uv.min()<5 or uv[:,0].max()>1274 or uv[:,1].max()>608:continue
        t=np.linalg.inv(B)@C
        angle=np.rad2deg(np.arctan2(t[0,0],abs(t[0,1])))
        gap=abs(t[0,3])-.21625-.070*abs(t[0,0])-.0465*abs(t[0,1])
        target=[.025+.15*((i*7)%15)/14,-.195+.39*((i*4)%15)/14,-29+58*((i*11)%15)/14]
        score=np.linalg.norm((np.array([gap,t[1,3],angle])-target)/[.15,.39,58])
        choices.append((score,C,gap,t[1,3],angle))
    _,C,gap,y,angle=min(choices,key=lambda a:a[0])
    robot=model(B,C,j['pieces'])
    q,T=overview_pose.solve(robot,B,cams['wrist'],scene.Q)
    print(i,np.round([1000*gap,1000*y,angle],1),np.round(q,2),flush=True)
    for view,base in [('search','wrist'),('aligned','wrist'),('side','shoulder_down'),('alternate','wrist'),('close','close'),('reserve','reserve')]:
        row=dict(original[i,base],view=view,T_world_clock=C.tolist(),output=str(dest/f'{i:02}-{view}.png'))
        if view=='aligned':row.update(T_world_cam=T.tolist(),T_world_wrist=T.tolist(),q=q.tolist(),focus=.46)
        if view=='alternate':row['tilt']=-j['tilt'] if j['tilt'] else .0751
        jobs.append(row)
(dest/'jobs').write_text(''.join(json.dumps(j)+'\n' for j in jobs))
