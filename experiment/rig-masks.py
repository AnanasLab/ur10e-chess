from pathlib import Path
import json,sys,cv2,numpy as np
sys.path.insert(0,str(Path('perception3').resolve()))
from engine import Engine
from measure import ray
e=Path('experiment');w=e/'midA'
model=Engine(w/'A/checkpoint_best_total.pth',w/'B.pt')
for name in ('game6-rig-comparison','game6-rig-heading'):
 for f in sorted((e/name).glob('*-knight-*.jobs')):
  stem,sq=f.stem.split('-knight-')
  measured=f.parent/(stem+'-measured.json')
  if not measured.exists():continue
  m=json.loads(measured.read_text());j=json.loads(f.read_text().splitlines()[0]); path=Path(j['output'])
  if not path.is_file():path=e/'game6-rig-comparison'/path.name
  im=cv2.imread(str(path))[:,:,::-1].copy();B=np.array(m['B']);o=m['pieces'][sq];xy=np.array([o['x'],o['y']])
  obs=model.knight(im,j,B,xy);v=min(obs,key=lambda o:np.linalg.norm(ray(j,[o['points'][0]],B)[0,:2]-xy))
  out=e/'rig-head-masks'/name;out.mkdir(exist_ok=True,parents=True)
  cv2.imwrite(str(out/(f.stem+'.png')),v['mask']*255)
  (out/(f.stem+'.json')).write_text(json.dumps({**v['heading_rad'],'center':ray(j,[v['points'][0]],B)[0,:2].tolist()}))
