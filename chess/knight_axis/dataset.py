"""Freeze the validation crops and hand measurements from previously acquired images."""
from model import *
from pathlib import Path
import sys,csv,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'knight_audit'))
import audit
from audit import marks,ray,arg
extras={r['id']:np.array([float(x) for x in list(r.values())[1:]]).reshape(2,2)/6+[599.5,319.5] for r in csv.DictReader(open('extra_marks.csv'))}
def prepare():
    rows=[];images=[]
    for group,src,sub in [('game',audit.rows,audit.D/'frames'),('outside',json.load(open('extra/extra.json')),Path('extra'))]:
        for s in src:
            if not s['view']:continue
            ref=arg(ray(s,extras[s['id']])) if group=='outside' else audit.refs(s)[0]
            prev=np.degrees(s['view']['yaw'])
            for mode in (['view','alt0','alt1','alt2'] if group=='game' else ['view']):
                path=sub/(s['id']+'_'+mode+'.jpg')
                full=cv.undistort(cv.imread(str(path)),audit.K,audit.dist)
                tile=crop(cv.cvtColor(full,cv.COLOR_BGR2GRAY),audit.K,s['T'],s['B'],s['xy'])
                images.append(tile)
                rows.append(dict(group=group,mode=mode,id=s['id'],run=s['run'],stamp=s['stamp'],name=s.get('san','')+' '+s['square'],symbol=s.get('job',{}).get('symbol','N'),ref=float(ref),logged=float(prev)))
    np.save('eval.npy',np.array(images))
    Path('labels.json').write_text(json.dumps(rows,ensure_ascii=False))
if __name__=='__main__':prepare()
