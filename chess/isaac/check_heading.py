"""Evaluate saved wrist RGB against the angle logged by PhysX. Geometry labels are scoring only."""
from game_isaac import *
from recorded_views import calibrated_view
from knight_heading import heading
from scenes import pose

def reset_angle(a):
    return round(np.degrees(np.arctan2(np.sin(a),np.cos(a))),2)

for root in map(Path,sys.argv[1:]):
    i=0
    for line in (root/"events.jsonl").read_text().splitlines():
        e=json.loads(line)
        if e['event']=='result':
            i=e['ply']
        if e['event']=='knight_view':
            photo=root/(e['stamp']+'.jpg')
            angles=e['knight']
            xy=np.array([angles['x'],angles['y']])
            scene=sorted(p for p in root.glob('*-scene.json') if p.name<photo.name)[-1]
            d=json.loads(scene.read_text())
            B=np.array(d["B"])
            cam,img=calibrated_view("wrist",cv2.imread(str(photo)))
            cam['T_world_cam']=camera_poses(e['q'])['wrist']
            template=heading(img,cam,B,xy,angles["yaw"])
            b=json.loads((root/f'state-{i-1:02}.json').read_text())
            M=min([np.linalg.solve(B,T) for k,T in b["objects"].items() if k.startswith('piece_')],key=lambda m:np.linalg.norm(m[:2,3]-xy))
            target=np.arctan2(M[1,0],M[0,0])
            overview=d['pieces'][e['square']]['yaw']
            print(root.name,e['square'],reset_angle(target),'errors overview, previous, current',*[reset_angle(o-target) for o in (overview,angles['yaw'],template)], 'center err',np.round(np.linalg.norm(xy-M[:2,3])*1000,1))
