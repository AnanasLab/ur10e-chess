"""Offline-only Isaac/PhysX replay. No controller, UR scripts or camera devices."""
from environment import ROOT, RUN
import sys, os, json, time, argparse, contextlib, traceback
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(RUN))
sys.path.extend([str(ROOT / ".venv/lib/python3.12/site-packages"),
                 str(Path.home() / "chess-perception-experiments/lightfit-v3-dec11/experiment/ml-env/lib/python3.12/site-packages")])
import cv2, numpy as np, chess
from scipy.interpolate import CubicSpline
from sorbonne import model, Config
from sorbonne.kit import Kit
from sorbonne.render import Renderer
from camera_rig import DEVICES, OVERVIEW, BY_SERIAL, CALIBRATIONS
from active_view import camera_poses
from hardware import Plan, home
from multiview import OverviewPerception
from observe_turn import Observer
from speed import TCP_LIMIT
from real_io import Link, PlanRejected
import play_real as policy, replay11


def dump(d):
    return json.dumps(d, default=lambda a: a.tolist(), ensure_ascii=False, allow_nan=False)


def configure():
    # Keep calibrated colour and lens effects at the native sensor resolutions.
    for name, c in CALIBRATIONS.items():
        model.RIG[name].update(K=c["K"], size=c["size"], D=c["D"])
    from sorbonne.optics import Response
    old = Response.__init__
    def init(self, legacy, data):
        name = next((name for name, value in calibrated.items() if value == data), None)
        if name is not None:
            c = CALIBRATIONS[name]
            w, h = c["size"]
            K = np.array(c["K"])
            grid = np.indices((h,w),np.float32)[::-1].transpose(1,2,0).copy()
            legacy.xy = cv2.undistortPoints(grid.reshape(-1,1,2), K, np.array(c["D"]),
                                             P=K).reshape(h,w,2) if any(c["D"]) else np.empty(0,np.float32)
            data = dict(data, shape=[h,w])
            if legacy.xy.size:
                np.clip(legacy.xy,0,[w-1,h-1],out=legacy.xy)
        old(self,legacy,data)
    calibrated = json.loads((ROOT/"artifacts/optics/studio-on.json").read_text())
    Response.__init__ = init


from actions import Actions
from replay_turn import Offline


class Sim(Actions):
    def __init__(self, args, stack):
        self.out = args.out
        seed = json.loads(args.seed.read_text())
        self.B = np.array(seed["B"])
        self.C = np.array(seed["C"])
        self.cfg = Config(engine="isaac", chess=True, quality="studio", led=True, physics_hz=args.hz)
        self.quality, self.led = self.cfg.quality, self.cfg.led
        self.hz, self.tick = self.cfg.physics_hz, 0
        self.q, self.pre = np.array(home["q"]), 192
        self.links = model.last(model.fk(self.q, self.pre))
        self.objects = model.objects(self.cfg, dict(board=self.B, clock=self.C,
                         pieces=seed["pieces"], clock_pressed=seed["pressed"]))
        print("Isaac",self.cfg.physics_hz, "Hz", self.B[:3,3],self.C[:3,3])
        self.backend = stack.enter_context(contextlib.closing(Kit(self.cfg)))
        self.truth = self.backend.reset(self.objects, self.links)
        self.renderer = stack.enter_context(contextlib.closing(Renderer(self)))
        for name,fn in self.renderer.responses.items():
            w,h = CALIBRATIONS[name]["size"]
            print(name,fn.xy.shape,getattr(fn,"shape","default"),flush=True)
            assert not fn.xy.size or fn.xy.shape == (h,w,2)
        self.renderer.reset(self.objects)
        self.render_s = self.phys_s = self.perception = 0.
        self.count = 0
        self.episode = []
        self.moves = []
        self.obj_names = list(self.truth["objects"])
        self.bad_contacts = set()
        self.frames(np.tile(self.q, (self.hz//4,1)), self.pre)

    @property
    def tilt(self):
        return self.truth["objects"]["rocker_mesh"]["tilt"]

    def frames(self, qs, pre):
        start = time.monotonic()
        frames = model.fk(qs, pre)
        self.links = model.last(frames)
        self.truth = self.backend.advance(len(qs),frames)
        trace = self.truth.pop("trace",[])
        for i, matrices in trace:
            self.episode.append(np.r_[qs[i],np.broadcast_to(pre,len(qs))[i],matrices.ravel()])
        self.moves.append(np.c_[qs,np.broadcast_to(pre,len(qs))])
        for c in self.truth["contacts"]:
            a,b = c["a"],c["b"]
            if a.startswith("piece_") and b.startswith("piece_"):
                self.bad_contacts.add(tuple(sorted((a,b))))
        self.q = qs[-1]
        self.pre = float(np.asarray(pre).reshape(-1)[-1])
        self.tick += len(qs)
        self.phys_s += time.monotonic()-start

    def checkpoint(self, i):
        if self.episode:
            np.savez(self.out/f"trajectory-{i:02}.npz", names=self.obj_names, samples=np.array(self.episode),
                     commands=np.vstack(self.moves), chunks=np.array([len(row) for row in self.moves]))
            self.episode=[]
            self.moves=[]
        state={k:v["pose"] for k,v in self.truth["objects"].items()}
        (self.out/f"state-{i:02}.json").write_text(dump(dict(q=self.q,pre=self.pre,objects=state,tilt=self.tilt)))

    def render(self):
        t = time.monotonic()
        _, rgb, timing = self.renderer.capture(self.links, camera_poses(self.q), self.truth["objects"])
        self.render_s += time.monotonic() - t
        self.count += 1
        return [cv2.cvtColor(rgb[BY_SERIAL[DEVICES[i]["serial"]]], cv2.COLOR_RGB2BGR) for i in OVERVIEW]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--hz",type=int,default=480)
    parser.add_argument("--steps",type=int,default=50)
    parser.add_argument("--near", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    t = time.monotonic()
    configure()
    with contextlib.ExitStack() as stack:
        sim = Sim(args, stack)
        print("Reset",time.monotonic()-t, "tilt",sim.tilt)
        net=stack.enter_context(contextlib.closing(OverviewPerception()))
        events=stack.enter_context((args.out/"events.jsonl").open("w",buffering=1))
        def log(event,**kw):
            print(dump(dict(event=event,wall=time.monotonic()-t,sim_s=sim.tick/sim.hz,**kw)),file=events)
        link = Offline(sim,net,log,near=args.near)
        moves = replay11.game(6)
        b = chess.Board()
        previous = b.copy()
        reserved=[]
        report=dict(seed=str(args.seed), B=sim.B,C=sim.C, hz=sim.hz,completed=0,steps=[],tcp_limit_m_s=TCP_LIMIT, near=args.near, success=False)
        def save():
            report.update(wall_s=time.monotonic()-t, sim_s=sim.tick/sim.hz, renders=sim.count,
                          render_s=sim.render_s, physics_s=sim.phys_s, inference_s=sim.perception)
            (args.out/"report.json").write_text(dump(report))
        try:
            for i in range(min(args.steps,len(moves))+1):
                start = time.monotonic()
                print("observe",i,"tilt",sim.tilt,flush=True)
                observed,d=policy.read_position(link,args.out,reserved,previous,journal=b)
                if i==min(args.steps,len(moves)):
                    sim.checkpoint(i)
                    report.update(final_observed=observed.fen(),success=i==len(moves))
                    break
                m=moves[i]
                print("plan",i+1,b.san(m),d["clock_method"],d.get("selected_piece_view"),flush=True)
                actions,plans=policy.plan_actions(link,observed,m,d)
                (args.out/f"{i:02}.plan").write_text(dump(plans))
                if link.observer.confirm()!=b.turn:
                    raise ValueError("clock confirmation before transfer failed")
                sim.bad_contacts.clear()
                sim.execute(plans)
                previous=b.copy()
                b.push(m)
                sim.checkpoint(i)
                measured={}
                fallen=[]
                loc={}
                for name,p in sim.truth["objects"].items():
                    if not name.startswith("piece_"):continue
                    local=np.linalg.solve(sim.B,p["pose"])
                    xy=local[:2,3]
                    uv=np.rint(xy/[.04423,.04454]+3.5).astype(int)
                    loc[name]=local[:3,3].tolist()+[float(local[2,2])]
                    if local[2,2]<.96:fallen.append(name)
                    if ((uv>=0)&(uv<8)).all():
                        sq=chess.square_name(int(uv[1]*8+uv[0]))
                        measured[sq]=measured.get(sq,"")+sim.objects[name]["symbol"]
                ref=policy.expected(b)
                wrong={k:[ref.get(k),measured.get(k)] for k in set(ref)|set(measured) if ref.get(k)!=measured.get(k)}
                clock_ok=bool(sim.tilt*(1 if b.turn else -1)>.045)
                row=dict(ply=i+1,move=m.uci(),wrong=wrong,fallen=fallen,clock=clock_ok,
                         contacts=sorted(sim.bad_contacts), seconds=time.monotonic()-start)
                log("result",positions=loc,**row)
                print("result",dump(row),flush=True)
                report["steps"].append(row)
                if wrong or fallen or not clock_ok or sim.bad_contacts:
                    raise ValueError("incomplete physical turn")
                report.update(completed=i+1)
                for _,seen,src,dst,z in actions:
                    policy.remember(reserved,seen,src,dst,z)
                report["reserved"]=reserved
                save()
        except BaseException as e:
            report["error"]=str(e)
            raise
        finally:
            save()
            print("timing", {k: v for k,v in report.items() if k.endswith("_s") or k=="completed"})


if __name__=="__main__":
    main()
