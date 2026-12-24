"""Write deterministic batches in the on-disk format used by both worker processes."""
from pathlib import Path
import sys,gzip,json
from scenes import sample
def ensure(e):
    e=e.resolve();e.mkdir(parents=True,exist_ok=True)
    for start in range(0,1000,10):
        path=e/f'batch-{start:05}.jsonl.gz'
        if path.exists():continue
        tmp=path.with_suffix('.tmp')
        with gzip.open(tmp,'wt') as f:
            for i in range(start,start+10):
                for item in sample(i,e):print(json.dumps(item,separators=(',',':')),file=f)
        tmp.replace(path)
if __name__=='__main__':ensure(Path(sys.argv[1]))

