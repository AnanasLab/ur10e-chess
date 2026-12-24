"""Use the rendering interval to train B on clean masks from 200 completed layouts."""
from pathlib import Path
import fcntl,os,subprocess,sys,time
from label_batches import link

def run(e):
    e=e.resolve()
    mid=e/'middle';mid.mkdir(exist_ok=True)
    lock=(mid/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    raw=mid/'data/raw';raw.mkdir(parents=True,exist_ok=True)
    batches=sorted(e.glob('batch-*.jsonl.gz'))[:20]
    for m in batches:
        group=e/'label-batches'/m.name.split('.')[0]
        while not (group/'complete').exists():time.sleep(5)
        for f in (group/'raw').iterdir():link(f,raw/f.name)
    while not (e/'warm/complete').exists():time.sleep(5)
    if not (mid/'complete').exists():
        subprocess.run([sys.executable,'perception3/refiner.py',str(mid/'data'),str(mid),'--resume',str(e/'warm/B/B.pt'),'--epochs','4','--workers','4'],check=True)
        (mid/'complete').touch()
    subprocess.run([sys.executable,'perception3/refiner_metrics.py',str(mid/'data'),str(mid/'B.pt'),str(mid/'geometry.json')],check=True)
    if not (mid/'A').exists():(mid/'A').symlink_to(e/'warm/A',target_is_directory=True)
    subprocess.run([sys.executable,'perception3/evaluate_video.py',os.environ['CHESS_VIDEO_RUNS'],str(mid),str(mid/'real.json')],check=True)
if __name__=='__main__':run(Path(sys.argv[1]))

