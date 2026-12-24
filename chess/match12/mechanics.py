"""Sensitivity experiment. The rocker has two resting states and compliant contact.
Neither the detent torque nor the compliance has been measured on the hardware.
"""

import physics as base
from physics import *
from copy import copy


@lru_cache(None)
def latched():
    m = copy(model())
    m.dof_damping[m.joint("clock_tilt").dofadr] = 0.004
    for i in range(8):
        g = m.geom("pad" + str(i))
        m.geom_priority[g.id] = 3
        g.solref[:] = [0.021, 1]
        g.solimp[:3] = [0.25, 0.55, 0.003]
    return m


class Physical(base.Sim):
    def __init__(self, *args):
        old = base.model
        m = latched()
        try:
            base.model = lambda: m
            super().__init__(*args)
        finally:
            base.model = old
        self.axis = m.joint("clock_tilt").dofadr[0]
        self.piece_geom = np.isin(self.bodies, list(self.ids))

    def step(self, *args, **kw):
        self.d.qfrc_applied[self.axis] = 0.003 * np.tanh(self.tilt[0] / 0.01)
        force = super().step(*args, **kw)
        g = self.d.contact.geom
        for u, v in g[self.piece_geom[g].all(axis=1)]:
            if self.bodies[u] != self.bodies[v]:
                self.collisions.add(tuple(sorted((self.bodies[u], self.bodies[v]))))
        return force

    def jaw(self, pre):
        closing = pre > self.pre and self.held is not None
        super().jaw(pre)
        if closing:
            self.gaps.append(self.r.gap * 1000)

    def execute(self, plans):
        self.collisions = set()
        self.gaps = []
        self.early = set()
        result = super().execute(plans)
        result.update(
            piece_contacts=sorted(self.collisions),
            gap_mm=self.gaps,
            early=sorted(self.early),
        )
        result["contacts"] += sorted(self.collisions)
        return result
