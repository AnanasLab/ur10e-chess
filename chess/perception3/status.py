"""Machine-readable progress of the single offline experiment."""
import csv,datetime,json,sys
from pathlib import Path
def main(root):
    frames=root/'frames';rgb={f.stem for f in frames.glob('*.png')};masks={f.stem for f in frames.glob('*.npy')}
    r=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),paired_frames=len(rgb&masks),rgb=len(rgb),batches=len(list(root.glob('*.rendered'))),label_batches=len(list(root.glob('label-batches/*/complete'))),environment_ready=(root/'ml-env-ready').exists(),full_dataset=(root/'dataset/complete').exists(),warm_checkpoint=(root/'warm/A/checkpoint_best_total.pth').exists(),full_A=(root/'weights/A/checkpoint_best_total.pth').exists(),full_B=(root/'weights/complete').exists(),refiner_checkpoint=(root/'weights/B.pt').exists(),real=(root/'real.json').exists())
    if (root/'warm/B/complete').exists():
        with (root/'warm/B/train.log').open() as f:
            rec=[json.loads(x) for x in f if x.startswith('{"epoch"')]
        if rec:r['warm_B']=rec[-1]
    for name in ['environment.json','game6/result.json','game6-warm/result.json']:
        q=root/name
        if q.exists():
            try:v=json.loads(q.read_text());r[name]={k:v.get(k) for k in (('gpu','torch','blender') if name=='environment.json' else ('mode','completed','error'))}
            except ValueError:pass
    for name in ['worker.log','ml-worker.log','production.log','render-worker.log']:
        p=root/name
        if p.exists():
            with p.open('rb') as f:
                f.seek(max(0,p.stat().st_size-5000));lines=[line[:240] for line in f.read().decode('utf-8','replace').splitlines() if line.strip() and not line.startswith('DEPRECATION:')]
            r[name]=lines[-4:]
    print(json.dumps(r))
if __name__=='__main__':main(Path(sys.argv[1]))

