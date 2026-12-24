from trial import *
from mechanics import Physical


class Inspect:
    def step(self, *args, **kw):
        force = super().step(*args, **kw)
        g = self.d.contact.geom
        for i in np.flatnonzero(self.robot[g].any(axis=1)):
            u, v = g[i]
            if not self.robot[u]:
                u, v = v, u
            obj = self.bodies[v]
            if (
                obj in self.ids
                and self.approach
                and obj == self.next
                and obj != self.held
            ):
                self.touches.setdefault(obj, []).append(float(self.d.time))
        return force


class Original(Inspect, Sim):
    pass


class Changed(Inspect, Physical):
    pass


def inspect(name):
    sim = (Changed if name.startswith("latch") else Original)(
        dict(pieces=initial(), stock=[]), True
    )
    b = chess.Board()
    for line in (D / f"{name}.jsonl").read_text().splitlines():
        r = json.loads(line)
        i = r["i"]
        if "sim_s" not in r:
            break
        tag = f"{name}{i:02}"
        plans = json.loads((W / (tag + ".plan")).read_text())
        sim.touches = {}
        res = assess(sim, plans, b, moves[i])
        assert res["pieces"] == r["pieces"]
        b.push(moves[i])
        err = [
            np.linalg.norm(xy(s) - [o["x"], o["y"]]) * 1000
            for s, o in res["pieces"].items()
        ]
        print(
            dump(
                dict(
                    i=i,
                    approach_contact_ms={
                        k: round((max(v) - min(v) + 0.002) * 1000)
                        for k, v in sim.touches.items()
                    },
                    max_mm=max(err),
                    mean_mm=np.mean(err),
                    contacts=res["contacts"],
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    inspect(sys.argv[1])
