"""Replay saved joint commands in dynamics and score against the record, never steering."""

from trial import *
from mechanics import Physical
from collections import Counter
import csv


class Review(Physical):
    def jaw(self, pre):
        closing = self.approach and self.held == self.next and pre > self.pre
        if self.held and pre < self.pre:
            self.carry = False
        super().jaw(pre)
        if closing:
            self.carry = True
            self.grips.append([self.held, 0, 0, float(self.r.gap * 1000)])

    def step(self, *args, **kw):
        force = super().step(*args, **kw)
        if self.carry and round(self.d.time / 0.002) % 10 == 0:
            names = self.bodies[self.d.contact.geom]
            pads = {
                v if u == self.held else u
                for u, v in names
                if u == self.held or v == self.held
            }
            self.grips[-1][1] += 1
            self.grips[-1][2] += int(not set(arm.PAD_NAMES) <= pads)
        return force


def read(name):
    return list(map(json.loads, (D / (name + ".jsonl")).read_text().splitlines()))


def verify(name):
    sim = Review(dict(pieces=initial(), stock=[]), True)
    sim.carry = False
    b = chess.Board()
    home = sim.q.copy()
    rows = []
    source = D / (name + ".partial")
    data = (
        list(map(json.loads, source.read_text().splitlines()))
        if source.exists()
        else read(name)
    )

    def follow():
        import time

        n = 0
        while True:
            current = (
                list(map(json.loads, source.read_text().splitlines()))
                if source.exists()
                else read(name)
            )
            for row in current[n:]:
                yield row
                n += 1
            if "watch" not in sys.argv or not source.exists():
                break
            time.sleep(2)

    for r in follow():
        i = r["i"]
        tag = f"{name}{i:02}"
        d = load(W / (tag + ".json"))
        before = sim.truth()[0]
        errors = []
        for s, o in d["pieces"].items():
            if s in before and before[s]["symbol"] == o["symbol"]:
                p = world(d["B"], [o["x"], o["y"], 0])
                q = world(B, [before[s]["x"], before[s]["y"], 0])
                errors.append(float(np.linalg.norm(p - q) * 1000))
        assert diff(b, d) == r["vision"]
        if not r.get("ok"):
            break
        plans = json.loads((W / (tag + ".plan")).read_text())
        sim.grips = []
        out = assess(sim, plans, b, moves[i])
        assert out["pieces"] == r["pieces"] and out["ok"]
        assert np.allclose(np.load(W / (tag + ".npy")), sim.trace, rtol=0, atol=1e-10)
        expected_stock = 32 - len(out["pieces"])
        assert len(out["stock"]) == expected_stock
        gap_err = [
            abs(g[3] - p["job"]["width"] * 1000) for g, p in zip(sim.grips, plans)
        ]
        assert len(sim.grips) == len(plans) - 1
        moved = [chess.square_name(moves[i].to_square)]
        if b.is_castling(moves[i]):
            moved.append(("f" if b.is_kingside_castling(moves[i]) else "d") + moved[0][1])
        placement = [
            float(
                np.linalg.norm(xy(s) - [out["pieces"][s]["x"], out["pieces"][s]["y"]])
                * 1000
            )
            for s in moved
        ]
        rows.append(
            dict(
                i=i,
                errors_mm=errors,
                placement_mm=placement,
                grips=sim.grips,
                gap_error_mm=gap_err,
                home_error_rad=float(max(abs(sim.d.qpos[sim.r.q] - home))),
                kind=(
                    "castle"
                    if b.is_castling(moves[i])
                    else "capture" if b.is_capture(moves[i]) else "ordinary"
                ),
            )
        )
        print(dump(rows[-1]), flush=True)
        b.push(moves[i])


if __name__ == "__main__":
    verify(sys.argv[1])
