"""Perturb an observed physical layout between turns in the simulator only."""
from game_isaac import (argparse, Path, contextlib, configure, Sim, model, chess, policy,
                        np, sys, json, dump, Offline, OverviewPerception, TCP_LIMIT, traceback)
from near import delta
sys.path.append(str(Path(__file__).resolve().parents[1]/'variable'/'v2'))
import bounds as g

def shift(T, B, x=0, y=0, yaw=0):
    c,s=np.cos(np.radians(yaw)),np.sin(np.radians(yaw))
    R=np.eye(4)
    R[:2,:2]=[[c,-s],[s,c]]
    T=T@R
    T[:3,3]+=B[:3,:2]@[x*.001,y*.001]
    return T

def reset(sim, B, C, seed, q0):
    sim.B,sim.C=B,C
    sim.q,sim.pre=q0.copy(),218
    sim.links=model.last(model.fk(sim.q,sim.pre))
    sim.objects=model.objects(sim.cfg,dict(board=B,clock=C,pieces=seed["pieces"],
                                            clock_pressed=seed["pressed"]))
    sim.truth=sim.backend.reset(sim.objects,sim.links)
    sim.renderer.reset(sim.objects)
    sim.moves.clear()
    sim.episode.clear()
    sim.bad_contacts.clear()
    sim.frames(np.tile(sim.q,(sim.hz//4,1)),sim.pre)

def check_move(sim, b):
    squares={}
    fallen=[]
    for name,p in sim.truth['objects'].items():
        if not name.startswith('piece_'):continue
        M=np.linalg.solve(sim.B,p['pose'])
        if M[2,2]<.96:fallen.append(name)
        u,v=np.rint(M[:2,3]/[.04423,.04454]+3.5).astype(int)
        if 0<=u<8 and 0<=v<8:
            sq=chess.square_name(int(v*8+u))
            squares[sq]=squares.get(sq,"")+sim.objects[name]["symbol"]
    return dict(correct=squares==policy.expected(b),fallen=fallen,contacts=sorted(sim.bad_contacts),
                clock=bool(sim.tilt<-.045))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=Path,required=True)
    parser.add_argument("--hz",type=int,default=480)
    args=parser.parse_args()
    configure()
    seed=json.loads(args.seed.read_text())
    with contextlib.ExitStack() as stack:
        sim=Sim(args,stack)
        net=stack.enter_context(contextlib.closing(OverviewPerception()))
        events=[]
        stream=stack.enter_context((args.out/'events.jsonl').open('w',buffering=1))
        def log(event,**kw):
            events.append(dict(event=event,**kw))
            print(dump(events[-1]),file=stream)
        link=Offline(sim,net,log,near=True)
        b=chess.Board()
        policy.read_position(link,args.out,[],b.copy(),journal=b)
        B0,C0=sim.B.copy(),sim.C.copy()
        q0=link.observer.return_q.copy()
        anchor=link.observer.reference
        results=[]
        for name,bs,cs,far in [
            ('both-small',(8,0,2),(0,15,-3),False),('board35',(35,),(),False),
            ('board60',(60,),(),True),('board12deg',(0,0,12),(),True),
            ('clock30',(),(0,30),False),('clock60',(),(0,60),True),
            ('clock12deg',(),(0,0,-12),True)]:
            row=dict(name=name,B=bs,C=cs,expect_far=far,success=False)
            try:
                B,C=shift(B0,B0,*bs),shift(C0,B0,*cs)
                collision=g.collision(B,C)
                if collision:raise ValueError(str(collision))
                link=Offline(sim,net,log,near=True)
                link.observer.return_q=q0.copy()
                link.observer.reference={k:v.copy() for k,v in anchor.items()}
                # In the cumulative test, measure 35 mm before an additional 25 mm.
                for target in ([shift(B0,B0,35),B] if name=='board60' else [B]):
                    reset(sim,target,C,seed,q0)
                    events.clear()
                    log("trial",name=name,B=target,C=C)
                    obs,d=policy.read_position(link,args.out,[],b.copy(),journal=b)
                    reuse=[e for e in events if e['event']=='reuse']
                    count=sum(e.get('kind')=='far' for e in events)
                    if target is not B:
                        row.update(first_reuse=reuse,first_far=count)
                        if count:raise ValueError("35 mm forced an initial far view")
                row.update(reuse=reuse,far_count=count,
                           board_error=delta(B,d['B']),clock_error=delta(C,d['C']))
                m=chess.Move.from_uci('e2e4')
                actions,plans=policy.plan_actions(link,obs,m,d)
                if link.observer.confirm()!=b.turn:raise ValueError("clock confirmation")
                sim.execute(plans)
                end=b.copy()
                end.push(m)
                row.update(check_move(sim,end))
                row['returned']=bool(np.max(abs(sim.q-link.observer.return_q))<.002)
                prev=len(events)
                policy.read_position(link,args.out,[],b.copy(),journal=end)
                row['extra_far']=sum(e.get('kind')=='far' for e in events[prev:])
                row['success']=bool(count==int(far) and row['returned'] and row['correct'] and
                                    row['clock'] and not (row['fallen'] or row['contacts'] or row['extra_far']))
            except Exception as exc:
                row.update(error=str(exc))
                traceback.print_exc()
            print('trial',dump(row))
            results.append(row)
            (args.out/'shifts.json').write_text(dump(dict(tcp_limit_m_s=TCP_LIMIT,trials=results)))

if __name__=="__main__":main()
