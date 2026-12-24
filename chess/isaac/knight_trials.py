"""Isolated test only. The controller receives the same recorded motion for every trial."""
from game_isaac import *
from scipy.spatial.transform import Rotation
from scenes import pose

def main():
    root=Path(sys.argv[1])
    run=json.loads((root/'report.json').read_text())
    seed=json.loads(Path(run['seed']).read_text())
    B,C=np.array(run['B']),np.array(run['C'])
    plan=json.loads((root/"02.plan").read_text())[0]
    job=plan["job"]
    lower,carry=plan["edges"]
    assert job['symbol']=='N' and lower['phase']=='lower' and carry['phase']=='place'
    aimed=model.last(model.fk(lower['q'][-1],job['open']))
    a,b=[np.linalg.solve(B,aimed[k+'_inner_finger_pad'])[:3,3] for k in ('left','right')]
    centre=(a+b)/2
    normal=(a-b)[:2]
    normal/=np.linalg.norm(normal)
    axis=np.array([normal[1],-normal[0]])
    if axis@[np.cos(job['yaw']),np.sin(job['yaw'])]<0:
        axis*=-1;normal*=-1
    yaw=np.arctan2(axis[1],axis[0])
    def error(T):
        angle=np.arctan2(T[1,0],T[0,0])-yaw
        return float(np.degrees(np.arcsin(np.sin(angle))))
    width=model.gap(aimed)*1000
    destination=np.linalg.solve(B,np.r_[job['dst'],1.])[:2]
    print('open',width,'jaw',job["open"],job["close"],'direction',np.rad2deg(yaw))
    with contextlib.ExitStack() as stack:
        sim=Sim.__new__(Sim)
        sim.hz=run['hz']
        sim.cfg=Config(engine="isaac",chess=True,quality="studio",led=True,physics_hz=sim.hz)
        sim.backend=stack.enter_context(contextlib.closing(Kit(sim.cfg)))
        path=np.array(lower["q"])
        # Replay the final 4 cm of the recorded vertical descent at the original rate.
        qs=model.fk(path,job["open"])
        z=(np.linalg.inv(B)@qs["left_inner_finger_pad"])[:,2,3]
        start=np.flatnonzero(z>z[-1]+.040)[-1]
        entry=dict(lower,q=path[start:],seconds=lower['seconds']-start*lower['dt'])
        start_wall=time.monotonic()
        out=stack.enter_context((root/'knight_trials.jsonl').open('x',buffering=1))
        for deg in (0,-5,5,-10,10,-15,15,-20,20):
            for mm in (0,1,-1,2,-2):
                theta=np.deg2rad(deg)
                u=yaw+theta
                # Offset is defined at the rectangle centre, not the circular base.
                direction=np.array([np.cos(u),np.sin(u)])
                xy=centre[:2]-.002175*axis+mm*.001*normal-.000825*direction
                knight=dict(symbol='N',x=xy[0],y=xy[1],yaw=u)
                sim.objects=model.objects(sim.cfg,dict(board=B,clock=C,pieces={'g1':knight},clock_pressed=seed["pressed"]))
                sim.pre=job["open"]
                sim.q=entry["q"][0]
                sim.phys_s=sim.tick=0
                sim.episode=[];sim.moves=[];sim.bad_contacts=set()
                sim.links=model.last(model.fk(sim.q,sim.pre))
                sim.truth=sim.backend.reset(sim.objects, sim.links)
                def state():
                    return np.linalg.solve(B,sim.truth["objects"]["piece_g1"]["pose"])
                sim.frames(np.tile(sim.q,(sim.hz//5,1)),sim.pre)
                initial=state()
                sim.motion(entry)
                before=state()
                sim.jaw(job['close'],True)
                closed=state()
                gap=model.gap(sim.links)*1000
                sim.motion(carry)
                end=state()
                sim.jaw(job['open'])
                sim.frames(np.tile(sim.q,(sim.hz//4,1)),sim.pre)
                final=state()
                t=np.array(sim.episode)
                index=list(sim.truth["objects"]).index("piece_g1")
                mats=np.linalg.inv(B)@t[:,7:].reshape(len(t),-1,4,4)[:,index]
                lift=float(1000*(mats[:,2,3].max()-initial[2,3]))
                residual=float(1000*np.linalg.norm(final[:2,3]-destination))
                cell=np.rint(final[:2,3]/[.04423,.04454]+3.5)
                fit=10*np.cos(theta)+28.35*abs(np.sin(theta))+2*abs(mm)<=width
                row=dict(deg=deg,mm=mm,rectangle_fit=bool(fit),
                     descent_shift_mm=float(1000*np.linalg.norm(before[:2,3]-initial[:2,3])),
                     initial_error=error(initial),entry_error=error(before),close_error=error(closed),
                     gap_mm=gap,lift_mm=lift,place_error_mm=residual,
                     placed=bool(np.all(cell==[5,2]) and final[2,2]>.96 and lift>10),
                     wall_s=time.monotonic()-start_wall)
                print(dump(row),file=out)
                print('trial',deg,mm,'lift',round(lift,1),'placed',row['placed'],round(row["wall_s"],1))
if __name__=="__main__":main()
