"""Alternative references, same-input comparison and robustness to center error."""
from evaluate import *
import sys
def stats(e):
    v=np.abs(wrap(e))
    return dict(n=len(v),mae=float(v.mean()),med=float(np.median(v)),worst=float(np.max(v)),gt5=int((v>5).sum()),gt10=int((v>10).sum()))
@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    pred=json.load(open('preds.json'))
    replay={(r['id'],r['mode']):r for r in json.load(open('replay.json'))}
    for r in pred:
        if r['group']=='game':
            o=replay[r['id'],r['mode']]
            r.update({k:o[k] for k in ('cad','refpre','guess')})
    idx=[i for i,r in enumerate(pred) if r['group']=='game' and r['mode']=='view']
    game=[pred[i] for i in idx]
    alt=[r for r in pred if r['mode']!='view']
    m={}
    for key in ['logged','cad','old','central','guess']:
        for ref in ['ref','refpre']:
            m[key+'-'+ref]=stats([r[key]-r[ref] for r in game])
        if key in ['cad','old']:
            m[key+'-neighbors']=stats([r[key]-r['ref'] for r in alt])
            rng=[]
            for r in game:
                rng.append(float(np.ptp(wrap([o[key]-r[key] for o in pred if o['id']==r['id']]))))
            m[key+'-variation']=stats(rng)
    x=torch.tensor(np.load("eval.npy")[idx],dtype=torch.float32)[:,None]
    net=Predictor('old.pt')
    obs=np.array([r['ref'] for r in game])
    for amount,dirs in [(1,4),(2,4)]:
        off=[(1,0),(-1,0),(0,1),(0,-1)]
        tiles=torch.cat([torch.roll(x,(i*2*amount,j*2*amount),(2,3)) for i,j in off])
        z=predict(net.net,tiles,net.ops)[0].rad2deg().numpy().reshape(dirs,len(x))
        m[f'shift-{amount}mm']=stats((z-obs).flatten())
    print(json.dumps(m,indent=2))
    Path('additional.json').write_text(json.dumps(m,indent=2))
    Path('full.json').write_text(json.dumps(pred,ensure_ascii=False))
if __name__=='__main__':run()
