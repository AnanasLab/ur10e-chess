"""Reuse one overview pose per layout, never reuse the previous observations."""
import numpy as np
from replay_turn import Rendered
import flow


def delta(reference, measured):
    local = np.linalg.solve(np.asarray(reference), np.asarray(measured))
    return dict(mm=float(1000*np.linalg.norm(local[:2,3])),
                deg=float(abs(np.degrees(np.arctan2(local[1,0],local[0,0])))))


def displacement(ref, scene):
    return {k:delta(ref[k],scene[k]) for k in ("B","C")}


class Near(Rendered):
    reference=None
    return_q=None

    def go_far(self, reason):
        q = self.current()
        p = self.planner
        p.pre = self.aperture()["POS"]
        self.reference = self.return_q = None
        self.scene = self.start_q = self.search = None
        if np.max(abs(p.q-q)) < .002:
            return
        edge = p.edge(q,p.home,"return")
        edge["pre"] = p.pre
        path = flow.join(p,[edge],"return")
        self.log("view_plan", kind="far", reason=reason, start=q, end=path["q"][-1],
                 speed=path["peak_tcp"], seconds=path["seconds"], enabled=True)
        self.move(path)

    def anchor(self, reply):
        if "scene" in reply:
            d=reply["scene"]
            self.reference={key:np.asarray(d[key]).copy() for key in ("B","C")}
            self.return_q=self.start_q.copy()
            self.log("anchor",q=self.return_q,**self.reference)
        return reply

    def frame(self, request):
        if self.reference is None:
            return self.anchor(super().frame(request))
        if request.get("alternate"):
            self.go_far("ambiguous position")
            return self.anchor(super().frame(dict(request,alternate=False)))
        self.scene = self.start_q = None
        q, reply = self.capture("scene")
        d=reply.get("scene")
        reason=reply.get("reason")
        changes={}
        if d is not None:
            changes=displacement(self.reference,d)
            exceeded=[k for k,x in changes.items() if x["mm"]>50 or x["deg"]>10]
            if exceeded:
                reason="layout "+",".join(exceeded)
        self.log("reuse",changes=changes,reason=reason)
        if reason or d is None:
            self.go_far(reason or "missing observation")
            return self.anchor(super().frame(request))
        expected=True if request.get("white_only") else request.get("expected_turn")
        if expected is not None and reply["white_turn"]!=expected:
            return dict(reason="Часы не соответствуют стороне партии",retry_view=True)
        self.start_q=q
        self.scene=d
        d.update(view_kind="near",view_q=q)
        return reply
