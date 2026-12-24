"""Offline diagnostic only. Reads saved events and plans, never connects to a robot."""
import json,sys
from pathlib import Path
import numpy as np
from basketball_policy.model import fk, pose, error
from flow import distance

def residual(row,ms):
    q=np.array(row["q"])+np.array(row["v"])*(ms/1000)
    e=error(pose(np.array(row["tcp"])),fk(q)[0] @ pose(np.array(row["offset"])))
    return dict(mm=1000*np.linalg.norm(e[:3]),mrad=1000*np.linalg.norm(e[3:]),
                code_norm=np.linalg.norm(e))

def audit(path):
    logs=[json.loads(line) for line in (path/'events.jsonl').open()]
    samples=[r for r in logs if r["event"]=="telemetry"]
    found=[]
    for i,r in enumerate(samples):
        e=residual(r,0)
        if e['code_norm']<.001:continue
        row=dict(sample=i+1,us=r['us'],running=r['running'],raw=e,
                 plus_2ms=residual(r,2),minus_2ms=residual(r,-2))
        if i and 0<r['us']-samples[i-1]['us']<350000:
            row.update(tcp_m_s=np.linalg.norm(np.subtract(r['tcp'][:3],samples[i-1]['tcp'][:3]))*
                       1e6/(r['us']-samples[i-1]['us']))
        found.append(row)
    result=dict(run=path.name,samples=len(samples),flagged=found,
                clock_report_N=[r["LOADMN"]/1000 for r in logs if r['event']=='press' and "LOADMN" in r])
    # Compute distance only if the failed sample is the last one and matches the
    # logged phase of the first edge of the selected plan.
    if found and found[-1]['sample']==len(samples):
        result['error']=next((r['error'] for r in reversed(logs) if r['event']=='error'),None)
        result['phase']=next((r['phase'] for r in reversed(logs) if r['event']=='move'),None)
        result['last_jaw']=next((r for r in reversed(logs) if r['event']=='jaw'),None)
        plans=sorted(path.glob('*.plan'))
        if plans:
            plan=json.loads(plans[-1].read_text())[0]
            edge=plan['edges'][0]
            if edge['phase']==result['phase']=='lower' and 'xyz' in edge:
                result.update(plan=plans[-1].name,symbol=plan['job']['symbol'],
                              tracking_mm=1000*distance(np.asarray(edge['xyz']),np.array(samples[-1]['tcp'][:3])))
    return result

if __name__=="__main__":
    results=[audit(Path(d)) for d in sys.argv[1:]]
    print(json.dumps(results,indent=2))
