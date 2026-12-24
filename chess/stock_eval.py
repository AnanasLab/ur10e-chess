"""Replay saved images. Only the scorer reads physics and body identities."""
import argparse, hashlib, json, time
import table
from pathlib import Path
import cv2, chess, numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from scene import B, world
from stock_refine import identify

ROOT=Path(__file__).resolve().parent/'evidence'


def image(folder,obs):
    rgb=cv2.imread(str(folder/f"view-{obs['ply']:03}.png"))
    return cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB),np.array(obs['board_pose']),np.array(obs['clock_pose'])


def truth(trace,dt,run,index):
    # The scene appends free joints in python-chess piece_map order.
    labels=[p.symbol() for p in chess.Board(run['fen']).piece_map().values()]
    t=run['moves'][index]['start'] if index<len(run['moves']) else run['sim_s']
    frame=trace[min(len(trace)-1,int(np.floor(t/dt+1e-6))-1)]
    poses=frame[-7*len(labels):].reshape(-1,7)
    out=[]
    for symbol,q in zip(labels,poses):
        if (q[:3]-B[:3,3])@B[:3,2]>=-.015:continue
        axis=B[:3,:3].T@Rotation.from_quat(np.roll(q[3:],-1)).as_matrix()[:,0]
        out.append((symbol,q[:3],np.arctan2(axis[1],axis[0])))
    return out


def score(expected,got,board):
    row=dict(expected=len(expected),detected=len(got),correct=0,mm=[],yaw_deg=[])
    if not expected or not got:return row
    distance=np.array([[np.linalg.norm(world(board,[o['x'],o['y'],o['z']])-p)*1000 for o in got]
                       for _,p,_ in expected])
    for i,j in zip(*linear_sum_assignment(distance)):
        k,_,yaw=expected[i];o=got[j]
        if distance[i,j]>20 or o['symbol']!=k:continue
        row['correct']+=1
        row['mm'].append(float(distance[i,j]))
        if k.lower()=='n':
            row['yaw_deg'].append(float(abs(np.degrees(np.angle(np.exp(1j*(o['yaw']-yaw)))))))
    return row


def stats(x):
    return dict(zip(('median','p95','max'),np.percentile(x,[50,95,100]).tolist())) if len(x) else {}


def summarize(rows):
    return dict(frames=len(rows),exact=sum(r['correct']==r['expected']==r['detected'] for r in rows),
                **{k:sum(r[k] for r in rows) for k in ['expected','detected','correct']},
                **{k:stats([x for r in rows for x in r[k]]) for k in ['mm','yaw_deg']})


def evaluate(folder):
    raw=(folder/'run.json').read_bytes()
    run=json.loads(raw)
    with np.load(folder/'trace.npz') as data:trace,dt=data['q'],float(data['dt'])
    rows=[]
    for i,o in enumerate(run['observations']):
        rgb,board,clock=image(folder,o)
        t=time.perf_counter();found=identify(rgb,board,clock,o.get('reserved'));elapsed=time.perf_counter()-t
        expected=truth(trace,dt,run,i)
        baseline=table.identify(rgb,board,clock) if run.get('refine_stock') else o['stock']
        rows.append(dict(ply=o['ply'],seconds=elapsed,old=score(expected,baseline,board),
                         new=score(expected,found,board),found=found))
    last=run['observations'][-1];hints=last['reserved']
    # Negative controls use actual empty pixels, including after a real simulated pickup.
    empty=identify(*image(folder,run['observations'][0]),hints)
    shifted=[dict(h,x=h['x']+.006,y=h['y']-.006) for h in hints]
    found=identify(*image(folder,last),shifted)
    moved=score(truth(trace,dt,run,len(rows)-1),found,np.array(last['board_pose']))
    removed={}
    for case in 'qrbn':
        loc=ROOT/'special'/case
        frames=json.loads((loc/'run.json').read_text())['observations']
        # Reuse the location from the previous RGB, after promotion removed that object.
        old=frames[1]['stock']
        removed[case]=dict(before=identify(*image(loc,frames[1]),old),after=identify(*image(loc,frames[2]),old))
    return dict(source=folder.name,run_sha256=hashlib.sha256(raw).hexdigest(),last_ply=last['ply'],
                game_error=run.get('error'),refinement_in_game=bool(run.get('refine_stock')),old=summarize([r['old'] for r in rows]),new=summarize([r['new'] for r in rows]),
                seconds=stats([r['seconds'] for r in rows]),negative_initial=dict(hints=len(hints),found=empty),
                shifted_last=moved,removed=removed,frames=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=ROOT/'photo-duel')
    p.add_argument('--out',type=Path,default=ROOT/'stock-current.json')
    args=p.parse_args()
    report=evaluate(args.folder)
    args.out.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='frames'},indent=2))
