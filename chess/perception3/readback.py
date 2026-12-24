"""Re-read the saved camera observations without re-executing or looking at the next move."""
import argparse,json,sys,time
from pathlib import Path
import cv2,chess.pgn
from scenes import ROOT,cams
from position import raw
sys.path.insert(0,str(ROOT/'match11'))
from geometry_baseline import distort
from view import observe,improved
from legacy_journal import reconcile

def run(root,out):
    game=chess.pgn.read_game((ROOT/'match6/game.pgn').open());refs=[game.board()]+[node.board() for node in game.mainline()]
    prev=chess.Board();rows=[];i=0
    while True:
        status=json.loads((root/'replay-journal/result.json').read_text());done=status['completed']
        if i>done:
            if done==50 or 'error' in status:break
            time.sleep(4);continue
        ims=[]
        for name in ('wrist','shoulder_down'):
            p=root/'replay-journal'/f'{i:02}-{name}.jpg'
            if not p.exists() and i==0:p=root/'replay-baseline'/p.name
            if not p.exists():break
            im=cv2.imread(str(p))
            if im is None:break
            ims.append(distort(im[:,:,::-1],cams[name]))
        if len(ims)<2:
            if 'error' in status:break
            time.sleep(3);continue
        t=time.monotonic();r=dict(physical_plies=i)
        try:
            scene=observe(ims);before=improved(ims,scene,'metric')
            prediction={s:o['symbol'] for s,o in before['pieces'].items()}
            ex=raw(refs[i]);r['raw_wrong']=[s for s in sorted(set(prediction)|set(ex)) if prediction.get(s)!=ex.get(s)]
            d,b,method=reconcile(ims,scene,prev);prev=b
            ref=raw(refs[i]);got=raw(b)
            r.update(method=method,clock_ok=bool(b.turn==refs[i].turn),wrong=[s for s in set(ref)|set(got) if ref.get(s)!=got.get(s)])
        except Exception as e:r['error']=str(e)
        r['seconds']=time.monotonic()-t;rows.append(r)
        out.write_text(json.dumps(dict(mode='fixed_legal_solver_on_saved_views',rows=rows),indent=2));i+=1
    print(len(rows),'views',sum(r.get('wrong')==[] and r.get('clock_ok',False) for r in rows),'correct')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.root,a.out)

