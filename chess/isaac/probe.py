"""Isolate grip mechanics by replaying the recorded approach on the preceding physical state."""
from game_isaac import *
def main():
    path=Path(sys.argv[1])
    i=int(sys.argv[2])-1
    args=SimpleNamespace(out=path,seed=Path(json.loads((path/"report.json").read_text())["seed"]),hz=480)
    seed=json.loads(args.seed.read_text())
    archive=np.load(path/f"trajectory-{i:02}.npz")
    cmd=archive["commands"]
    state=json.loads((path/f"state-{i-1:02}.json").read_text())
    plan=json.loads((path/f"{i:02}.plan").read_text())[0]
    job=plan["job"]
    a=np.where((np.diff(cmd[:,6])>0)&(cmd[:-1,6]==job['open']))[0][0]
    q=cmd[a,:6]
    print(a,q,job["symbol"])
    with contextlib.ExitStack() as stack:
        sim=Sim.__new__(Sim)
        sim.cfg=Config(engine="isaac",chess=True,quality="studio",led=True,physics_hz=args.hz)
        sim.hz=args.hz
        sim.objects=model.objects(sim.cfg,dict(board=seed['B'],clock=seed['C'],pieces=seed["pieces"],clock_pressed=seed["pressed"]))
        for k,v in sim.objects.items():
            if k.startswith("piece_"):
                v['pose']=np.asarray(state['objects'][k])
        name=min((k for k in sim.objects if k.startswith("piece_")),key=lambda k: np.linalg.norm(sim.objects[k]["pose"][:3,3]-job["src"]))
        sim.backend=stack.enter_context(contextlib.closing(Kit(sim.cfg)))
        sim.pre=job["open"]
        sim.q=q
        sim.phys_s=sim.tick=0
        sim.episode=[];sim.moves=[];sim.bad_contacts=set()
        sim.links=model.last(model.fk(sim.q,sim.pre))
        sim.truth=sim.backend.reset(sim.objects, sim.links)
        sim.frames(np.tile(sim.q,(100,1)),sim.pre)
        def show(s):
            t=sim.truth["objects"][name]["pose"]
            print(s,round(model.gap(sim.links)*1000,2),np.round(sim.pads(),2),np.round(t[:3,3]*1000,2),round(t[2,2],3))
        show("before")
        sim.jaw(job["close"],True)
        show("stop")
        for edge in plan["edges"]:
            if edge['phase'] in ('lift','carry','place'):
                sim.motion(edge)
                show(edge['phase'])
if __name__=="__main__":main()
