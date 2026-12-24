from audit import *
from zipfile import ZipFile,ZIP_DEFLATED
keep=['assets/n.stl','live/cameras.json','live/camera_rig.py','layout.json','variable/v2/bounds.py','variable/v2/colliders.json','variable/v2/training_inputs.py']+['perception3/'+x+'.py' for x in ('data','knight_heading','recorded_views','scenes')]
files=[ROOT/x for x in keep]
files += [p for p in HERE.iterdir() if p.suffix in ('.md','.csv','.py','.cjs','.html')]
files += [p for p in D.iterdir() if p.suffix in ('.json','.jsonl','.csv','.html','.png')]
files += [p for p in (D/'frames').glob('*.jpg') if p.stem.split('_')[1] in ('pre','gripped','view','alt0','alt1','alt2')]
files += list((D/'seq').glob('*.jpg'))+[D.parent/'game6-20261212-final'/'edit.json']
with ZipFile(D/'method.zip','w',compression=ZIP_DEFLATED,compresslevel=2) as z:
 for p in files:z.write(p,p.relative_to(ROOT.parent))
