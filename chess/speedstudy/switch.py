"""Measure the last crossing into the correct clock state, at 2 ms resolution."""

from metrics import *
from combined import Combined
from verify import Review
from trial import assess
import time


class Timing:
    def execute(self, plans):
        self.t0 = self.d.time
        self.sign = -np.sign(self.tilt[0])
        self.last = 0.0
        self.top = 0.0
        self.prev = None
        self.tcp_id = self.m.body("tcp").id
        return super().execute(plans)

    def step(self, *args, **kw):
        force = super().step(*args, **kw)
        if self.sign * self.tilt[0] < 0.045:
            self.last = self.d.time - self.t0
        xyz = self.d.xpos[self.tcp_id]
        if self.prev is not None:
            self.top = max(self.top, np.linalg.norm(xyz - self.prev) / 0.002)
        self.prev = xyz.copy()
        return force


class Old(Timing, Review):
    pass


class New(Timing, Combined):
    pass


name = sys.argv[1]
sim = (Old if name == "latchCross" else New)(dict(pieces=initial(), stock=[]), True)
sim.carry = False
b = chess.Board()
for i, move in enumerate(moves):
    while True:
        a = records(name)
        if len(a) > i:
            break
        if not (S / (name + ".partial")).exists():
            sys.exit("incomplete")
        time.sleep(3)
    r = a[i]
    sim.grips = []
    result = assess(sim, json.loads((W / f"{name}{i:02}.plan").read_text()), b, move)
    assert result["ok"] and result["pieces"] == r["pieces"] and sim.last > 0
    b.push(move)
    print(
        dump(
            dict(
                i=i,
                clock_s=r["vision_s"] + r["plan_s"] + sim.last + 0.002,
                peak_m_s=sim.top,
            )
        ),
        flush=True,
    )
