"""Read one recorded position per session in each available view and in fusion."""
from pathlib import Path
import argparse,json,cv2,numpy as np
from evaluate_video import SESSIONS,windows,frames
from engine import Engine
from scenes import cams
from position import raw

def run(e,root,w,out):
    detector=Engine(w/'A/checkpoint_best_total.pth',w/'B.pt')
    res=[]
    for s in SESSIONS:
        d=root/s
        caps={c:cv2.VideoCapture(str(d/(c+'.mp4'))) for c in cams if (d/(c+'.mp4')).exists()}
        try:
            ix,b,t=next(windows((d/'moves.jsonl').read_text().splitlines())); views=frames(d,t,caps)
            for subset in [[v] for v in views]+[views]:
                item={'session':s,'views':[c['camera'] for c,_ in subset]};res.append(item)
                try:
                    scene=detector.observe(subset)
                    got={sq:r['symbol'] for sq,r in scene['pieces'].items()};ex=raw(b)
                    item.update(missing=sorted(set(ex)-set(got)),extra=sorted(set(got)-set(ex)),wrong={s:[ex[s],got[s]] for s in set(ex)&set(got) if ex[s]!=got[s]},duplicates=scene['duplicates'],clock=scene.get('clock_error',scene.get('white_turn')),board=np.asarray(scene['B']).tolist())
                    item['detections']={s:[r['symbol'],round(r['x'],3),round(r['y'],3),r['views']] for s,r in scene['pieces'].items()}
                except (ValueError,RuntimeError,cv2.error) as ex:item['error']=repr(ex)
                out.write_text(json.dumps(res,indent=2))
        finally:
            for c in caps.values():c.release()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('experiment',type=Path);p.add_argument('archive',type=Path);p.add_argument('weights',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.experiment,a.archive,a.weights,a.out)

