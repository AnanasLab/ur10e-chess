from model import *
from pathlib import Path
import json,csv
def wrap(d):
    return (np.asarray(d)+90)%180-90

@torch.inference_mode()
def evaluate():
    torch.set_num_threads(3)
    x=torch.tensor(np.load("eval.npy"),dtype=torch.float32)[:,None]
    samples=json.load(open('labels.json'))
    results={}
    for name in ['old','central']:
        m=Predictor(name+'.pt')
        p,q=predict(m.net,x,m.ops)
        results[name]=p.rad2deg().numpy()%180
        results[name+'-single']=torch.cat([m.net(v[:,:,24:-24,24:-24]) for v in x.split(32)]).numpy()
        a,b=results[name+'-single'].T
        results[name+'-single']=np.degrees(np.arctan2(b,a))*.5%180
    for i,r in enumerate(samples):
        for k,v in results.items():
            r[k]=float(v[i])
    for s in samples:
        if s['mode']=='view':
            print(s['id'],s['name'],'ref, logged, old, central; error logged old central',np.round([s['ref']%180,s['logged']%180,s['old'],s['central']]+[wrap(s[k]-s['ref']) for k in ('logged','old','central')],2))
    stats={}
    for group in ('game','white','black','alt','outside','all'):
        if group=='alt': chosen=[s for s in samples if s['mode']!='view']
        else:chosen=[s for s in samples if s['mode']=='view' and (s['group']==group or group=='all' or (s['group']=='game' and s['symbol']==dict(white='N',black='n').get(group)))]
        stats[group]={}
        for method in (['logged'] if group!='alt' else [])+list(results):
            e=abs(wrap([s[method]-s['ref'] for s in chosen]))
            stats[group][method]=dict(n=len(e),mae=float(e.mean()),median=float(np.median(e)),worst=float(e.max()),gt5=int((e>5).sum()),gt10=int((e>10).sum()))
            print(group,method,*[round(z,3) for z in stats[group][method].values()])
    variances=[]
    for i in range(0,60,4):
        angles=np.array([s['old'] for s in samples[i:i+4]])
        variances.append(float(np.ptp(wrap(angles-angles[0]))))
    print('spreads',np.round(variances,2))
    stats['render_spreads']=variances
    for dataset in ('old','central'):
        e=np.load(dataset+'-test.npy')
        stats[dataset+'-synth']=dict(n=len(e),mae=float(e.mean()),p95=float(np.percentile(e,95)),worst=float(e.max()))
    Path('metrics.json').write_text(json.dumps(stats,indent=2))
    with open('angles.csv','w',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        keys=['logged','old','central','central-single']
        writer.writerow(['group','id','name','mode','reference_axis']+keys+['abs_err_'+k for k in keys]+['stamp','run'])
        for s in samples:
            writer.writerow([s[k] for k in ['group','id','name','mode']]+[round(s['ref']%180,3)]+[round(s[k]%180,3) if k!='logged' or s['mode']=='view' else '' for k in keys]+[round(float(abs(wrap(s[k]-s['ref']))),3) if k!='logged' or s['mode']=='view' else '' for k in keys]+[s['stamp'],s['run']])
    Path('preds.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2))
if __name__=="__main__":evaluate()
