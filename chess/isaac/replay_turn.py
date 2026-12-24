"""Simulated joints and sensors only. Use the same Observer and planner as play."""
from types import SimpleNamespace
import json
import numpy as np
import time, cv2
from camera_rig import OVERVIEW
from hardware import Plan
from active_view import camera_poses
from observe_turn import Observer
from real_io import PlanRejected


class Rendered(Observer):
    def __init__(self, sim, net, log):
        self.sim = sim
        super().__init__([SimpleNamespace(i=i) for i in OVERVIEW], net, sim.out, log,
                         lambda: sim.q, sim.motion, lambda: dict(POS=round(sim.pre),OBJ=3,GTO=1),
                         lambda: None)

    def capture(self, mode, **kwargs):
        sim = self.sim
        pixels = sim.render()
        q = sim.q.copy()
        if mode == "knight":
            pixels = pixels[:1]
        stamp = f"{sim.count:04}-{mode}"
        t = time.monotonic()
        reply = self.model.observe(self.feeds[:len(pixels)], pixels, mode=mode,
                                   poses=camera_poses(q), **kwargs)
        elapsed = time.monotonic() - t
        sim.perception += elapsed
        if mode in ("search","scene","knight"):
            cv2.imwrite(str(sim.out/(stamp+".jpg")),pixels[0])
        if sim.count == 1:
            for i, image in enumerate(pixels):
                cv2.imwrite(str(sim.out/f"start{i}.jpg"),image)
        self.log(mode, time_s=elapsed, q=q, reason=reply.get("reason"),
                 white=reply.get("white_turn"),method=reply.get("scene",{}).get("clock_method"))
        if "reason" in reply:
            print(stamp,reply["reason"])
        reply["stamp"] = stamp
        return q, reply


class Offline:
    active_views = True
    play = True

    def __init__(self, sim, net, log, *, near=False):
        if near:
            from near import Near
            self.observer = Near(sim,net,log)
        else:
            self.observer = Rendered(sim,net,log)
        self.sim = sim
        self.planner = Plan()
        self.pending = []

    @staticmethod
    def grasp_options(action, B):
        from placements import options
        yield from options(action, B)

    def request(self, op, **args):
        if op == "knight":
            return self.observer.inspect(**args)
        if op != "plan":
            raise ValueError(op)
        if not args.get("append"):
            self.pending = []
        try:
            plan = self.planner.make(args["job"], self.pending[-1] if self.pending else None,
                                     start_q=self.observer.start_q)
        except ValueError as exc:
            raise PlanRejected(str(exc)) from exc
        self.pending.append(plan)
        return dict(plan=plan)

    def frame(self, **args):
        reply = self.observer.frame(args)
        if "scene" not in reply:
            raise ValueError(reply.get("reason", "No scene"))
        # Only the destination of the last, fully audited edge changes.
        # The close-up for a knight may change start_q later on.
        view = getattr(self.observer,"return_q",None)
        if view is not None:
            self.planner.q=view.copy()
            self.planner.home=self.planner.tcp(view)
        return reply, True
