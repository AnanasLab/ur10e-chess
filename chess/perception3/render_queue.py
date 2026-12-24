"""Render supplied batches without waiting for PyTorch installation. Linux worker owns one lock."""
from pathlib import Path
import argparse,fcntl,gzip,json,os,shutil,subprocess,sys
def run(out,blender,samples):
    root=Path(__file__).resolve().parents[1];out=out.resolve()
    lock=(out/'render.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    logs=out/'logs';logs.mkdir(exist_ok=True)
    batches=sorted(out.glob('batch-*.jsonl.gz'))
    if not batches:raise ValueError('No scene manifests')
    for m in batches:
        mark=m.with_suffix('.rendered')
        if mark.exists():continue
        log=logs/(m.stem+'.log')
        with gzip.open(m,'rb') as jobs, log.open('ab') as f:
            p=subprocess.Popen([blender,'-b',str(root/'variable/v2/LightFit.blend'),'--disable-autoexec','--python-exit-code','1','-P',str(root/'variable/v2/render_lightfit.py'),'--','-','--gpu','--skip','--samples',str(samples)],cwd=root,stdin=subprocess.PIPE,stdout=f,stderr=f)
            try:shutil.copyfileobj(jobs,p.stdin)
            finally:p.stdin.close()
            if p.wait():raise RuntimeError(str(log))
        with gzip.open(m,'rt') as f:
            for l in f:
                j=json.loads(l);p=Path(j['output'])
                if not p.exists() or not p.with_suffix('.npy').exists():raise ValueError(p)
        mark.touch();print('rendered',m.name,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('blender');p.add_argument('--samples',type=int,default=8);a=p.parse_args();run(a.out,a.blender,a.samples)

