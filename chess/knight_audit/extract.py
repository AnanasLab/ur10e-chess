"""Read-only archive extraction. Uses the wrist sensor, robot logs and the saved plans."""
from pathlib import Path
import cv2,numpy as np,json,shutil
from active_view import camera_poses
from hardware import width
from scipy.spatial.transform import Rotation
from camera_rig import DEVICES
from basketball_policy.model import fk
cv2.setNumThreads(1)
runs=["real-20261212-212813-1532484","real-20261212-214717-1555024","real-20261212-220440-1568749"]
def read(p):return json.loads(p.read_text())
def dump(j):return json.dumps(j,default=lambda x:x.tolist(),ensure_ascii=False)
samples=[]
out=Path('frames')
out.mkdir(exist_ok=True)
for k,name in enumerate(runs):
    path=Path.home()/'chess-play'/'runs'/name
    video=Path(read(path/'recording.json')['folder'])
    mov=[json.loads(l) for l in (video/'moves.jsonl').read_text().splitlines()]
    assert [r['serial'] for r in mov if r.get('name')=='wrist' and r['event']=='camera']==[DEVICES[2]['serial']]
    cap=cv2.VideoCapture(str(video/'wrist.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,3])
    assert cap.isOpened()
    ev=[json.loads(l) for l in (path/'events.jsonl').read_text().splitlines()]
    t0=np.median([r['time']-r['video_s'] for r in mov if r['video_s'] is not None])
    tele=[r for r in ev if r['event']=='telemetry']
    def grab(sec,n):
        frame=round(sec*15)
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
        ok,im=cap.read()
        if not ok:raise RuntimeError((sec,frame))
        cv2.imwrite(str(out/(n+'.jpg')),im,[1,96])
    for i,r in enumerate(ev):
        if r['event']!='view':continue
        if r['mode']=='scene':scene=read(path/(r['stamp']+'.json'));stamp=r['stamp']
        if r['mode']!='knight':continue
        err=r.get('reason')
        if err:
            sq='c6'; ply=38;san='19…Na5';uid='38a';kv=None
        else:
            kv=ev[i+1]; assert kv['event']=='knight_view'
            sq=kv['square']
            p=next(x for x in mov if x['time']>=r['time'] and x.get('status')=='planned')
            ply=p['ply'];uid='%02d'%ply;san=p['san']
        obs=scene['pieces'][sq]
        B=np.array(scene['B'])
        T=camera_poses(r['q'])['wrist']
        item=dict(id=uid,run=name,video=video.name,ply=ply,san=san,square=sq,B=B,T=T,xy=[obs['x'],obs['y']],view=kv and kv['knight'],error=err,stamp=r['stamp'],image_time=r['time']-t0,overview=scene['cameras'][0]['T_world_cam'])
        for suffix,s in [('view',r['stamp']),('wide',stamp)]:shutil.copyfile(path/(s+'-0.jpg'),out/f'{uid}_{suffix}.jpg')
        for q,sec in enumerate([-.12,.2,.4]):grab(r['time']-t0+sec,uid+'_alt'+str(q))
        if not err:
            plans=read(path/f'{ply:03}.plan')
            j,job=next((j,e['job']) for j,e in enumerate(plans) if e['job'].get('symbol','').lower()=='n')
            lower=[n for n in range(i,len(ev)) if ev[n].get('phase')=='lower' and ev[n]['event']=='move'][j]
            hold=next(n for n in range(lower,len(ev)) if ev[n]['event']=='jaw' and ev[n]['OBJ']==2)
            close=next(n for n in range(hold-1,lower,-1) if ev[n]['event']=='close_command')
            release=next(n for n in range(hold+1,len(ev)) if ev[n]['event']=='jaw' and ev[n]['OBJ']==3)
            def last(n):return next(ev[t] for t in range(n-1,-1,-1) if ev[t]['event']=='telemetry')
            def angle(n):
                axis=B[:3,:3].T@fk(np.array(last(n)['q']))[0][:3,0]
                return np.degrees(np.arctan2(axis[1],axis[0]))-90
            t=ev[close]['time']-t0
            item.update(idx=j,phase=ev[lower]['time']-t0,close=t,hold=ev[hold]['time']-t0,release=ev[release]['time']-t0,
                axis=angle(close),axis_held=angle(hold),axis_dest=angle(release),job={key:job[key] for key in ['symbol','src','dst','yaw','axis_deg','turn_deg','open','close']},gap=width(ev[hold]['POS'])*1000,open_gap=width(job['open'])*1000,
                Tclose=camera_poses(last(close)['q'])['wrist'],Theld=camera_poses(last(hold)['q'])['wrist'])
            for suffix,ts in [('pre',t-.31),('touch',t+.05),('gripped',item['hold']-.13),('lift',item['hold']+.62),('after',item['release']-.12)]:
                grab(ts,uid+'_'+suffix)
        samples.append(item)
        print(uid,sq,round(item.get('axis',0),2),item.get('gap'),err,flush=True)
    cap.release()
Path("samples.json").write_text(dump(samples))
