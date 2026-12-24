from experiment import *
replay=[json.loads(line) for line in open(D/'replay.jsonl')];out=[]
def arc(a):
    x=np.deg2rad(2*np.array(a))
    return np.degrees(np.angle(np.mean(np.exp(1j*x))))/2
for s in rows:
 if s.get('job') is None:continue
 r=[x for x in replay if x['id']==s['id']]
 obs=r[0]['readings'][0]
 results=[]
 for k,z in enumerate(r):
    obj=z['readings'][0]
    for m in ['full','pixels','prior','center']:
        mode=z['frame'] if m in ['full','pixels'] else 'view'
        prior=obj['network'] if m in ['full','prior'] else obs['network']
        xy=obj['pos'] if m in ['full','center'] else obs['pos']
        sol=score_cad(s,mode,xy,prior)['replay']['theta']
        results.append(dict(id=s['id'],condition=m,frame=z['frame'],angle=sol))
 out+=results
print('spread, mean largest angular separation on 4-frame groups')
for h in ['full','pixels','prior','center']:
 ds=[]
 for uid in marks:
    a=np.array([v['angle'] for v in out if v['id']==uid and v['condition']==h])
    ds.append(np.max(abs(wrap(a[:,None]-a))))
 print(h,ds,np.mean(ds))
print('averaging CAD')
avg=[]
for s in rows:
 if 'job' not in s:continue
 vals=[v['angle'] for v in out if v['id']==s['id'] and v['condition']=='full']
 avg.append(abs(wrap(arc(vals)-refs(s)[0])))
print(np.mean(avg),max(avg))
(D/'variants.json').write_text(json.dumps(out))
