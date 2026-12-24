"""Simulated simultaneous jaw and arm control. No hardware commands."""

from verify import Review
from trial import *
from physics import DT, cal
import time

S = Path(__file__).resolve().parent


class Parallel(Review):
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
            idx = np.flatnonzero(xyz[:, 2] - xyz[0, 2] >= 0.075)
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


if __name__ == "__main__":
    name = sys.argv[1]
    src = (D if name == "latchCross" else S) / name
    sim = Parallel(dict(pieces=initial(), stock=[]), True)
    sim.carry = False
    b = chess.Board()
    for i, move in enumerate(moves):
        while True:
            active = src.with_suffix(".partial")
            rows = (
                (active if active.exists() else src.with_suffix(".jsonl"))
                .read_text()
                .splitlines()
            )
            if len(rows) > i:
                break
            if not active.exists():
                sys.exit("source stopped")
            time.sleep(2)
        ref = json.loads(rows[i])
        if not ref.get("ok"):
            sys.exit("source failed")
        plans = json.loads((W / f"{name}{i:02}.plan").read_text())
        sim.grips = []
        r = assess(sim, plans, b, move)
        b.push(move)
        delta = max(
            [
                1000
                * np.hypot(
                    o["x"] - ref["pieces"][s]["x"], o["y"] - ref["pieces"][s]["y"]
                )
                for s, o in r["pieces"].items()
                if s in ref["pieces"]
            ],
            default=0,
        )
        print(
            dump(
                dict(
                    i=i,
                    sim_s=r["sim_s"],
                    saved=ref["sim_s"] - r["sim_s"],
                    ok=r["ok"],
                    contacts=r["contacts"],
                    early=r["early"],
                    clock=r["clock_ok"],
                    peak_N=r["peak_N"],
                    grips=sim.grips,
                    joined=sim.joined,
                    delta_mm=delta,
                    stock=len(r["stock"]),
                )
            ),
            flush=True,
        )
        if not r["ok"]:
            break
