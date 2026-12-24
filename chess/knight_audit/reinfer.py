"""Instrument the same detector, refiner and CAD heading on saved sensor frames."""
from pathlib import Path
import cv2,numpy as np,json
from engine import Engine
from recorded_views import calibrated_view
from measure import ray
from data import project
from scenes import pose
from knight_heading import heading
root=Path("experiment/rig-adapt/weights")
model=Engine(root/"A/checkpoint_best_total.pth",root/"B.pt")
rows=json.load(open('/audit/samples.json'))
for mode in ('view','alt0','alt1','alt2'):
 for s in rows:
    uid=s['id']
    cam,image=calibrated_view("wrist",cv2.imread('/audit/frames/'+uid+'_'+mode+'.jpg'))
    cam['T_world_cam']=np.array(s['T'])
    B=np.array(s['B'])
    xy=np.array(s['xy'])
    detections=model.knight(image,cam,B,xy)
    def base(o):return ray(cam,[o['points'][0]],B)[0,:2]
    items=[]
    for o in detections:
        pos=base(o)
        vector=np.diff(ray(cam,o['points'][1:3],B,.048)[:,:2],axis=0)[0]
        network=o.get('heading_rad',{}).get('network',np.arctan2(vector[1],vector[0]))
        cad=o.get('heading_rad',{}).get('cad')
        item=dict(name=o['name'],refiner=o.get('refiner_class'),score=float(o['score']),box=o['box'],network=float(np.degrees(network)),cad=None if cad is None else float(np.degrees(cad)),pos=pos.tolist(),offset=float(1000*np.linalg.norm(pos-xy)))
        items.append(item)
    items.sort(key=lambda i:i['offset'])
    print(json.dumps(dict(id=uid,frame=mode,readings=items),default=lambda x:x.tolist()),flush=True)
