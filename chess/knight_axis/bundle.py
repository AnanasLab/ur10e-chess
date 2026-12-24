"""Publish and verify exactly the downloadable files with no dependencies on the rest of the workspace."""
from pathlib import Path
import tempfile,subprocess,sys,zipfile,base64,re,cv2 as cv,numpy as np,shutil,csv
out=Path('../../chess-design/knight-axis')
out.mkdir(exist_ok=True,parents=True)
files='README.md model.py old.pt central.pt old.npz train.py synth.py bench.py bench.json evaluate.py eval.npy labels.json replay.json compare.py report.py layout.html check.py old.jpg central.jpg old-test.npy central-test.npy old-train.json central-train.json old.log central.log metrics.json additional.json comparison.csv index.html preds.json full.json'.split()
def run(cmd,root):
    subprocess.run([sys.executable,cmd],cwd=root,check=True,stdout=subprocess.DEVNULL)
for cmd in ['evaluate.py','compare.py','report.py']:run(cmd,'.')
with zipfile.ZipFile(out/'knight-axis.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name in files:z.write(name)
for name in ['index.html','comparison.csv']:shutil.copyfile(name,out/name)
with tempfile.TemporaryDirectory() as d:
    p=Path(d)
    with zipfile.ZipFile(out/'knight-axis.zip') as ar:
        assert ar.testzip() is None
        ar.extractall(d)
    for cmd in ['evaluate.py','compare.py','report.py','check.py']:
        run(cmd,p)
        print('PASS',cmd,flush=True)
    for f in ['index.html','comparison.csv']:
        assert (out/f).read_bytes()==(p/f).read_bytes()
    with np.load(p/'old.npz') as data:
        assert len(data['x'])==1986
        groups=[{s.split('/')[-1].split('-')[0] for s in data['name'][data['split']==split]} for split in ['train','valid','test']]
        assert [len(g) for g in groups]==[754,93,96]
        assert sum(map(len,groups))==len(set.union(*groups))
    print('PASS dataset, disjoint splits')
html=(out/'index.html').read_text()
assert html.count('<svg ')==html.count('<article ')==19
assert html.count('type="checkbox"')==5 and '@@' not in html
t=re.findall('base64,([A-Za-z0-9+/=]+)',html)
assert len(t)==21
for i,s in enumerate(t):
    x=cv.imdecode(np.frombuffer(base64.b64decode(s),np.uint8),0)
    assert x is not None
    if i<19:assert x.shape==(80,80)
z=list(csv.DictReader((out/'comparison.csv').open(encoding='utf-8-sig')))
assert len(z)==64
sel=[q for q in z if q['group']=='game' and q['frame']=='view']
assert len(sel)==15
for key in ('live_error_deg','cad_error_deg','axis_net_error_deg'):
    vals=np.array([float(i[key]) for i in sel])
    print(key,np.round([vals.mean(),np.median(vals),vals.max()],3),sum(vals>5))
print('PASS archive + identical CSV/HTML for 19 observations, 45 adjacent crops, 21 embedded images')
