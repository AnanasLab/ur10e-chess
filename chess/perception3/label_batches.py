"""Package completed RGB batches in parallel, then combine COCO image IDs without duplicating large files."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import fcntl,json,os,time
from data import package,read,CATS,save
def label(job):
    m,out=job
    root=out/'label-batches'/m.name.split('.')[0]
    root.mkdir(parents=True,exist_ok=True)
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (root/'complete').exists():
            package(read(m),root);(root/'complete').touch()
    return root
def link(src,dst):
    if not dst.exists():os.link(src,dst)
def merge(groups,out):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'merge.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (out/'complete').exists():return
        (out/'raw').mkdir(exist_ok=True)
        for folder in groups:
            for src in (folder/'raw').iterdir():link(src,out/'raw'/src.name)
        for split in ['train','valid','test']:
            dest=out/split;dest.mkdir(exist_ok=True)
            combined=dict(categories=CATS,images=[],annotations=[])
            for group in groups:
                data=json.loads((group/split/'_annotations.coco.json').read_text())
                offset=len(combined['images'])
                for image in data['images']:
                    image['id']+=offset;combined['images'].append(image)
                    src=group/split/image['file_name'];link(src,dest/src.name)
                for ann in data['annotations']:
                    ann['id']=len(combined['annotations'])+1;ann['image_id']+=offset;combined['annotations'].append(ann)
            save(dest/'_annotations.coco.json',combined)
        (out/'complete').touch()
def prepare(out,manifests,dest,workers=4):
    # Schedule as each renderer batch commits, without making CPU labelling wait for the last RGB.
    remaining=list(manifests);groups={}
    with ProcessPoolExecutor(workers) as ex:
        pending={}
        while remaining or pending:
            for m in remaining[:]:
                if m.with_suffix('.rendered').is_file() and len(pending)<2*workers:
                    pending[ex.submit(label,(m,out))]=m;remaining.remove(m)
            for f in list(pending):
                if f.done():groups[pending.pop(f)]=f.result()
            if remaining or pending:time.sleep(1)
    merge([groups[m] for m in manifests],dest)
    return dest


if __name__=='__main__':
    import sys
    out=Path(sys.argv[1]).resolve(); ms=sorted(out.glob('batch-*.jsonl.gz')); prepare(out,ms,out/'dataset',4)
