"""Compare predicted geometry with the simulator only after inference has returned."""
from pathlib import Path
import json,argparse,time
import cv2,numpy as np
from engine import Engine
from data import SYMS
from position import raw,resolve
import chess

def run(m,w,out):
    jobs=[json.loads(x) for x in m.read_text().splitlines()]
    inputs=[({k:j[k] for k in ('camera','size','K','T_world_cam')},cv2.imread(j['output'])[:,:,::-1].copy()) for j in jobs]
    model=Engine(w/'A/checkpoint_best_total.pth',w/'B.pt')
    t=time.monotonic();d=model.observe(inputs)
    j=jobs[0];B=np.array(j['T_world_board']);C=np.array(j['T_world_clock'])
    ex={}
    for o in j['pieces']:
        xy=(np.linalg.inv(B)@o['T'])[:2,3];q=np.rint(xy/[.04423,.04454]+3.5).astype(int)
        if all(0<=i<8 for i in q):ex[chr(97+q[0])+str(q[1]+1)]=(o['symbol'],np.asarray(o['T'])[:3,3])
    r={'time_s':time.monotonic()-t,'B':d['B'].tolist(),'board_center_mm':1000*float(np.linalg.norm(d['B'][:3,3]-B[:3,3])),'board_angle_deg':float(np.rad2deg(np.arccos(np.clip((np.trace(B[:3,:3].T@d['B'][:3,:3])-1)/2,-1,1)))),'stock':len(d['stock']),'dups':d['duplicates'],'clock_method':d.get('clock_method'),'turn':d.get('white_turn'),'clock_error':d.get('clock_error'),'clock_case_mm':1000*float(np.linalg.norm(C[:3,3]-d['C'][:3,3])) if 'C' in d else None,'point_in_true_clock':(np.linalg.inv(C)@[*d['point'],1]).tolist() if 'point' in d else None,'clock':d.get('pressed'),'missing':sorted(set(ex)-set(d['pieces'])),'extra':sorted(set(d['pieces'])-set(ex))}
    dec,why=resolve(d,chess.Board());r['resolved']=dec.board_fen() if dec else why
    r['pieces']={sq:[o['symbol'],ex[sq][0],round(1000*np.linalg.norm((d['B']@[o['x'],o['y'],o['z'],1])[:3]-ex[sq][1]),1)] for sq,o in d['pieces'].items() if sq in ex}
    out.write_text(json.dumps(r,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('m',type=Path);p.add_argument('w',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.m,a.w,a.out)

