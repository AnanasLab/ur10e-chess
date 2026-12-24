"""Timed open-loop UR commands. Pads are compliant, pieces remain dynamic throughout."""
import numpy as np
from scipy.interpolate import CubicSpline
from sorbonne import model

class Actions:
    def motion(self, edge):
        assert np.max(abs(self.q - edge["q"][0])) < .002
        qs = np.asarray(edge["q"])
        t = np.arange(len(qs))*edge["dt"]
        u = np.arange(1, round(edge["seconds"]*self.hz)+1)/self.hz
        path = CubicSpline(t,qs,bc_type="clamped")(np.minimum(u,t[-1]))
        self.frames(path, self.pre)

    def jaw(self, pre, closing=False):
        if abs(self.pre - pre) < 1e-4:
            return
        n = round(.55*self.hz)
        u = np.arange(1,n+1)/n
        positions = self.pre+(pre-self.pre)*u*u*(3-2*u)
        if closing:
            for i in range(0,n,4):
                p=positions[i:i+4]
                self.frames(np.tile(self.q,(len(p),1)),p)
                left,right=self.pads()
                if min(left,right)>1.05:
                    break
            print("jaw",round(self.pre,2),"gap",round(model.gap(self.links)*1000,2),
                  "pad N",round(left,3),round(right,3))
        else:
            self.frames(np.tile(self.q,(n,1)),positions)
        self.frames(np.tile(self.q,(round(.12*self.hz),1)),self.pre)

    def pads(self):
        loads = {}
        for c in self.truth["contacts"]:
            a,b = c["a"],c["b"]
            if a.startswith("piece_"):
                a,b=b,a
            if a.endswith("_finger_pad") and b.startswith("piece_"):
                pair = loads.setdefault(b, [0.,0.])
                pair[int(a.startswith("right"))] += c["normal_N"]
        return max(loads.values(),key=min,default=(0.,0.))

    def force(self, other=None):
        return sum(c["normal_N"] for c in self.truth["contacts"] if
                   any("finger_pad" in k for k in [c["a"],c["b"]]) and
                   (other is None or other in (c["a"], c["b"])))

    def stroke(self,e):
        qs=np.asarray(e["q"])
        length=np.linalg.norm(np.subtract(e["goal"][:3],e["start"][:3]))
        curve=CubicSpline(np.linspace(0,length,len(qs)),qs)
        start=self.tilt
        x=v=peak=0.
        hit=False
        for _ in range(2000):
            if hit and x < 1.e-6:
                break
            n=20 if x < .05 or hit else 1
            points=[]
            for j in range(n):
                target=(-min(.25,e["speed"],np.sqrt(1.2*x)) if hit else
                        min(.05,e["speed"],np.sqrt(1.2*(length-x))))
                v+=np.clip(target-v,-.6/self.hz,.6/self.hz)
                x=np.clip(x+v/self.hz,0,length)
                points.append(x)
            self.frames(curve(points),self.pre)
            peak=max(peak,self.force("paddle"))
            hit |= peak >= 6. or x >= length-1.e-6
        print("rocker", round(start,4), round(self.tilt,4),"peak",round(peak,3))
        return peak

    def execute(self, plans):
        for plan in plans:
            job=plan["job"]
            for e in plan["edges"]:
                phase=e["phase"]
                if phase=="lower":
                    self.jaw(job["open"])
                if phase=="press":
                    self.stroke(e)
                    continue
                self.motion(e)
                if phase=="lower":
                    self.jaw(job["close"], True)
                elif phase=="place":
                    self.jaw(job["open"])
                elif phase=="high":
                    self.jaw(218)
        self.frames(np.tile(self.q,(self.hz//5,1)),self.pre)
