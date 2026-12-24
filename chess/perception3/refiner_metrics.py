"""Validation of localization with raster masks. This isolates head B from proposal/association errors."""
from pathlib import Path
import argparse,json
import cv2,numpy as np,torch
from data import SYMS
from measure import ray
from refiner import CLS,Net,input4,decode
def statistics(v):
    return dict(n=len(v),median=float(np.median(v)),p95=float(np.percentile(v,95))) if v else dict(n=0)
def run(root,w,out,split,device):
    net=Net().to(device).eval();net.load_state_dict(torch.load(w,map_location=device,weights_only=True))
    counts={};views={};tot=correct=0;cl=[];clock_pts=[];angle=[];base=[]
    for f in sorted((root/'raw').glob('*.json')):
        m=json.loads(f.read_text())
        if m['split']!=split:continue
        B=np.array(m['T_world_board']);C=np.array(m['T_world_clock'])
        im=cv2.imread(str(f.with_suffix('.jpg')))[:,:,::-1].copy()
        ids=cv2.imread(str(f.with_name(f.stem+'-id.png')),0)
        rows=[(int(k),o) for k,o in m['objects'].items() if o['area']>=12 and o['name'] in CLS]
        if not rows:continue
        inputs=[input4(im,ids==k,o['visible']) for k,o in rows]
        dets=decode(net,inputs,device)
        for (_,o),d in zip(rows,dets):
            orig=o['name']; got=CLS[int(np.argmax(d['probs']))]; key=orig+':'+got
            counts[key]=counts.get(key,0)+1;tot+=1;correct+=int(orig==got)
            v=views.setdefault(m['view'],[0,0]);v[0]+=int(orig==got);v[1]+=1
            if orig in SYMS and 'base' in o and o['base'] is not None:
                # Difference of intersections at a common reference height.
                pts=ray(m,[o['base'],d['points'][0]],B)
                base.append(float(1000*np.linalg.norm(pts[0]-pts[1])))
                if orig.lower()=='n' and len(o.get('axis',[]))==2:
                    tru=np.diff(ray(m,o['axis'],B,0.048)[:,:2],axis=0)[0]
                    est=np.diff(ray(m,d['points'][1:3],B,0.048)[:,:2],axis=0)[0]
                    a=np.arctan2(est[1],est[0])-np.arctan2(tru[1],tru[0])
                    angle.append(float(abs(np.rad2deg(np.arctan2(np.sin(a),np.cos(a))))))
            if orig=='clock' and o['readable']:
                cl.append(int(int(np.argmax(d['state']))==o['state']))
                clock_pts.extend(np.linalg.norm(np.asarray(o['contacts'])-d['points'][11:13],axis=1).tolist())
    result=dict(model='B with visible ground-truth masks',split=split,objects=tot,correct=correct,views=views,confusion=counts,base_error_mm_at_board_plane=statistics(base),knight_heading_deg=statistics(angle),readable_clock={'correct':sum(cl),'n':len(cl)},clock_contact_reprojection_px=statistics(clock_pts))
    out.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['confusion','views']}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('weights',type=Path);p.add_argument('out',type=Path);p.add_argument('--split',default='valid');p.add_argument('--device',default='cuda');a=p.parse_args()
    run(a.root,a.weights,a.out,a.split,a.device)

