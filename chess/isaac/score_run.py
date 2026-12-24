"""Audit the recorded dynamics after execution, without feeding any labels to play."""
from pathlib import Path
import numpy as np
import sys, json, math

def read(f):
    return json.loads(f.read_text())


def percentiles(values):
    if not values:return {}
    return {name:round(float(n),4) for name,n in zip(("min","p50","p95","max"),np.percentile(values,[0,50,95,100]))}


def audit(root):
    report=read(root/"report.json")
    events=[json.loads(s) for s in (root/"events.jsonl").read_text().splitlines()]
    B=np.array(report['B'])
    completed=report["completed"]
    turns=[]
    lifts=[]
    unmoved=[]
    errors=[]
    angles=[]
    heights=[]
    all_times=[]
    raw=[]
    confusions={}
    seed=read(Path(report["seed"]))
    for i in range(completed):
        plans=read(root/f"{i:02}.plan")
        step=report["steps"][i]
        with np.load(root/f"trajectory-{i:02}.npz") as f:
            names=f['names'].tolist()
            rows=f['samples']
            samples=rows[:,7:].reshape(len(rows),-1,4,4)
            if not np.all(np.isfinite(samples)) or np.max(abs(samples[:,:,3,:]-[0,0,0,1]))>.0001:
                raise ValueError(f'Bad poses at {i}')
        # Compare actual motion in the board's metric frame to the targets.
        bodies={key:np.linalg.inv(B)@samples[:,j] for j,key in enumerate(names) if key.startswith("piece_")}
        positions={k:v[0,:3,3] for k,v in bodies.items()}
        selected=[]
        for plan in plans:
            job=plan["job"]
            if job['kind']!="transfer":continue
            local=np.linalg.solve(B,np.r_[job["src"],1.])[:3]
            k=min(positions,key=lambda key:np.linalg.norm(positions[key]-local))
            if k in selected: raise ValueError(f"duplicate transfer at {i}")
            selected.append(k)
            track=bodies[k]
            lift=(track[:,2,3].max()-track[0,2,3])*1000
            lifts.append(lift)
            heights.append((k,round(float(lift),2)))
            if job['symbol'].lower()=='n':
                frame=np.array(job["B"])[:3,:3]
                axis=B[:3,:3].T@frame@np.array([np.cos(job['yaw']),np.sin(job['yaw']),0.])
                angle=np.arctan2(axis[1],axis[0])-np.arctan2(track[0,1,0],track[0,0,0])
                angles.append(float(abs(np.degrees(np.arcsin(np.sin(angle))))))
        for k,track in bodies.items():
            if k not in selected:
                unmoved.append(float(1000*np.max(np.linalg.norm(track[:,:3,3]-positions[k],axis=1))))
        turns.append(dict(ply=i+1,move=step["move"],wall_s=step["seconds"],frames=len(rows),transfers=heights[-len(selected):]))
    # Truth is read from the beginning of each ply, before executing the observed move.
    # This score concerns measured occupied squares; class correction is separate.
    for i in range(completed+int(bool(report.get("final_observed")))):
        path=root/f'trajectory-{i:02}.npz'
        if not path.is_file():continue
        with np.load(path) as a:
            P=a["samples"][0,7:].reshape(-1,4,4)
            state={str(k):np.linalg.solve(B,m) for k,m in zip(a['names'],P) if k.startswith('piece_')}
        truth={}
        for k,m in state.items():
            u,v=np.rint(m[:2,3]/[.04423,.04454]+3.5).astype(int)
            if 0<=u<8 and 0<=v<8:
                truth[chr(97+u)+str(1+v)]=(seed['pieces'][k.removeprefix('piece_')]['symbol'],m[:2,3])
        # Each capture in the event stream increments the sensor counter.
        # Only the last accepted scene for each position is scored.
        if i==0:
            stages={};ply=0;number=0
            for event in events:
                mode=event["event"]
                if mode=="result":ply=event["ply"]
                if mode in ("scene","search","clock","knight"):
                    number+=1
                    all_times.append(event["time_s"])
                    if mode=="scene":
                        observed=root/f"{number:04}-scene.json"
                        if observed.exists():stages[ply]=observed
        if i not in stages:continue
        obs=read(stages[i])
        raw.append({sq:o["symbol"] for sq,o in obs["pieces"].items()}=={sq:v[0] for sq,v in truth.items()})
        for sq,o in obs["pieces"].items():
            if sq in truth:
                p=np.linalg.solve(B,np.asarray(obs["B"])@[o["x"],o["y"],0,1])[:2]
                errors.append(float(1000*np.linalg.norm(p-truth[sq][1])))
                if truth[sq][0] != o['symbol']:
                    pair=truth[sq][0]+' -> '+o['symbol']
                    confusions[pair]=confusions.get(pair,0)+1
    summary=dict(completed=completed,transfers=len(lifts),min_lift_mm=percentiles(lifts).get("min"),
        bystander_excursion_mm=percentiles(unmoved),grasp_axis_error_deg=percentiles(angles),
        knights=len(angles),observations=len(raw),raw_exact=sum(raw),base_xy_error_mm=percentiles(errors),
        matched_bases=len(errors),class_confusions=confusions,inference_call_s=percentiles(all_times),wall_per_ply=percentiles([r["wall_s"] for r in turns]),
        clock_confirmed=sum(s["clock"] for s in report["steps"][:completed]))
    print(json.dumps(summary,ensure_ascii=False))
    (root/"score.json").write_text(json.dumps(dict(summary=summary,turns=turns),indent=2))

if __name__=="__main__":audit(Path(sys.argv[1]))
