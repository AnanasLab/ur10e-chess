"""Recompute TCP speeds from the calibrated DH chain and saved 480 Hz commands."""
import json, sys
from pathlib import Path
from collections import Counter
import numpy as np
from basketball_policy.model import dh
from score_run import read, audit


def tcp(q,offset):
    theta, a, d, alpha = dh
    f=np.broadcast_to(np.eye(4),(len(q),4,4))
    c,s=np.cos(q+theta),np.sin(q+theta)
    u,v=np.cos(alpha),np.sin(alpha)
    M=np.tile(np.eye(4),(len(q),1,1))
    for j in range(6):
        x,y=c[:,j],s[:,j]
        M[:,0,:]=np.stack([x,-y*u[j],y*v[j],x*a[j]],1)
        M[:,1,:]=np.stack([y,x*u[j],-x*v[j],y*a[j]],1)
        M[:,2,1:]=[v[j],u[j],d[j]]
        f=f@M
    return (f@np.r_[offset,1.])[:,:3]

def evaluate(root):
    r=read(root/'report.json')
    audit(root)
    score=read(root/'score.json')['summary']
    events=[json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
    views=Counter(e['kind'] for e in events if e['event']=='view_plan')
    obs=Counter(e['event'] for e in events if e['event'] in ['scene','search','clock','knight'])
    reuse=[e for e in events if e['event']=='reuse']
    first=next(e for e in events if e['event']=='search')
    peaks=[]
    prev=np.array(first['q'])
    seconds=[first['sim_s']]+[e['sim_s'] for e in events if e['event']=='result']
    for i in range(r['completed']+1):
        path=root/f'trajectory-{i:02}.npz'
        if not path.exists():continue
        with np.load(path) as f:
            q=f['commands'][:,:6]
        xyz=tcp(np.vstack([prev,q]),[0.,0.,.2405])
        speeds=np.linalg.norm(np.diff(xyz,axis=0),axis=1)*r['hz']
        peaks.append(float(max(speeds)))
        prev=q[-1]
    result=dict(name=root.name,hz=r["hz"],tcp_limit_m_s=r['tcp_limit_m_s'],
                peak_m_s=max(peaks),peaks_by_block_m_s=peaks,
                ok=r['success'],completed=r['completed'],final=r.get("final_observed"),
                wall_s=r['wall_s'],sim_s=r['sim_s'],moves_s=seconds[-1]-seconds[0],
                total_inference_s=r['inference_s'],render_s=r['render_s'],
                move_durations_s=np.diff(seconds).tolist(),views=dict(views),obs=dict(obs),
                reuses=sum(not e['reason'] for e in reuse),score=score,
                failed_reuses=[e for e in reuse if e['reason']],
                issues=[s for s in r['steps'] if s['fallen'] or s['wrong'] or s['contacts'] or not s['clock']],
                strokes_peak_N=[float(l.split()[-1]) for l in (root/'log').read_text().splitlines() if l.startswith('rocker ')])
    if r.get("error"):result.update(error=r['error'])
    return result

def main(folder):
    old,new=[evaluate(folder/d) for d in ['b40','n40']]
    a,b=[read(folder/d/'report.json') for d in ['b40','n40']]
    shifts=read(folder/'dist40'/'shifts.json')
    assert all(a[k]==b[k] for k in ['seed','B','C','hz','tcp_limit_m_s'])
    assert [s['move'] for s in a['steps']]==[s['move'] for s in b['steps']]
    summary=dict(seed=a['seed'],same_final_position=old['final']==new['final'],
                 saved_motion_s=old['moves_s']-new['moves_s'],
                 saved_per_ply_s=(old['moves_s']-new['moves_s'])/len(a['steps']),
                 saved_motion_pct=100*(1-new['moves_s']/old['moves_s']),
                 shifts_success=sum(r['success'] for r in shifts['trials']))
    output=dict(summary=summary,baseline=old,near=new,shifts=shifts)
    (folder/'dist40'/'comparison.json').write_text(json.dumps(output,indent=2,ensure_ascii=False))
    print(summary)
    for result in old,new:
        print({k:v for k,v in result.items() if isinstance(v,(float,int,str)) or k in ['views','obs']})

if __name__=='__main__':main(Path(sys.argv[1]))
