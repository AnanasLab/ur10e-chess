"""Additional archived previews outside the three segments of the real game."""
from pathlib import Path
import cv2 as cv,numpy as np,json,shutil
from active_view import camera_poses
out=Path('extra');out.mkdir(exist_ok=True)
samples=[]
for folder in sorted((Path.home()/'chess-play/runs').glob('real-20261212-*')):
    if folder.name.split('-')[2] in ('212813','214717','220440'):continue
    ev=folder/'events.jsonl'
    if not ev.exists():continue
    scene=None
    for line in ev.open():
        r=json.loads(line)
        if r['event']=='view' and r['mode']=='scene' and (folder/(r['stamp']+'.json')).exists():scene=json.loads((folder/(r['stamp']+'.json')).read_text())
        if r['event']!='knight_view':continue
        sq=r['square'];obs=scene['pieces'][sq];uid='A'+str(len(samples)+1)
        p=folder/(r['stamp']+'-0.jpg')
        shutil.copyfile(p,out/(uid+'_view.jpg'))
        samples.append(dict(id=uid,run=folder.name,square=sq,B=scene['B'],T=camera_poses(r['q'])['wrist'].tolist(),xy=[obs['x'],obs['y']],view=r['knight'],stamp=r['stamp']))
        print(uid,sq,p)
(out/'extra.json').write_text(json.dumps(samples))
