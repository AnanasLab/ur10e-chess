"""Simulated simultaneous jaw and arm control. No hardware commands."""

from verify import Review
from trial import *
from physics import DT, cal
import time

S = Path(__file__).resolve().parent


class Combined(Review):
    def execute(self, plans):
        self.opening = plans[0]["job"]["open"]
        self.first = True
        self.clock = next(e for e in plans[-1]["edges"] if e["phase"] == "high")
        self.joined = []
        return super().execute(plans)

    def jaw(self, pre):
        if self.first and self.approach and pre == self.opening:
            return
        return super().jaw(pre)

    def run(self, qs, angles):
        if self.first:
            self.first = False
            target = self.opening
            delay = 0.0
            label = "approach"
        elif self.clock is not None and np.allclose(
            qs[-1], self.clock["q"][-1], atol=1e-8
        ):
            # Wait until the hand has cleared the released piece. Use planned TCP,
            # never scene truth. No change to jaw timing during loaded travel.
            xyz = np.asarray(self.clock["xyz"])
            idx = np.flatnonzero(
                (xyz[:, 2] - xyz[0, 2] >= 0.075)
                | (np.linalg.norm(xyz[:, :2] - xyz[0, :2], axis=1) >= 0.065)
            )
            if not len(idx):
                return super().run(qs, angles)
            delay = idx[0] * self.clock["dt"]
            self.clock = None
            target = 218
            label = "clock"
        else:
            return super().run(qs, angles)
        if self.pre == target:
            return super().run(qs, angles)
        extra = max(0, int(np.ceil((delay + 1.10) / DT)) - len(qs))
        qs = np.pad(qs, ((0, extra), (0, 0)), mode="edge")
        u = np.clip((np.arange(len(qs)) * DT - delay - 0.18) / 0.55, 0, 1)
        u = u * u * (3 - 2 * u)
        angles = cal[self.pre]["angle_rad"] * (1 - u) + cal[target]["angle_rad"] * u
        super().run(qs, angles)
        self.pre = target
        self.joined.append([label, delay, 1.10 - extra * DT])
