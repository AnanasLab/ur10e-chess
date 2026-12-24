"""Cartesian pick, carry, place and physical clock press. No object pose writes."""

from scene import *
import time


def clearance(src, dst, k, others, *, measured=False):
    import envelopes as env
    # Base disk swept along the segment. At gripper height use the footprint
    # of the padded fingers, with a small allowance for registration error.
    v = dst - src
    high = 0.0
    obstacles = []
    for s, o in others.items():
        p = np.array([o["x"], o["y"]])
        t = np.clip((p - src) @ v / max(v @ v, 1e-12), 0, 1)
        j = o["symbol"].lower()
        dist = np.linalg.norm(p - src - t * v)
        z = -np.inf
        top = (env.HEIGHT if measured else a.HEIGHT)[j] + o.get("z", 0)
        radius = env.RADIUS[j] if measured else a.BASE[j]/2
        moving = env.RADIUS[k] if measured else a.BASE[k]/2
        margin = .006 if measured else .003
        if dist < moving + radius + margin:
            z = top
        finger = np.hypot(0.015, a.WIDTH[k] / 2 + 0.009)
        # Swept pad clearance is independent of the selected grasp point.
        if dist < finger + radius + (.009 if measured else .001):
            z = max(z, top - a.GRASP[k] + 0.006)
        # A diagonal passes the adjacent diagonals. A knight sweeps a 2 by 3
        # rectangle. Include these cells even for a slightly off-centre pickup.
        steps = np.rint(np.abs(v / a.PITCH)).astype(int)
        if sorted(steps) == [1, 2] and np.all(
            abs(p - (src + dst) / 2) < abs(v) / 2 + 0.012
        ):
            z = top
        if steps[0] == steps[1] and dist < 0.038:
            z = top
        if z > 0:
            obstacles.append(s)
            high = max(high, z)
    return high + 0.010, obstacles


class Run:
    def __init__(self, seed=0, fen=chess.STARTING_FEN):
        self.m, self.d, self.r, self.p = build(seed, fen)
        m = self.m
        self.ids = np.array([m.body(n).id for n in self.p])
        self.syms = list(self.p.values())
        self.types = np.array([m.body(i).name for i in m.geom_bodyid])
        self.robot = np.isin(self.types, [b["name"] for b in arm.MODEL["bodies"]])
        self.names = [m.geom(i).name for i in range(m.ngeom)]
        self.trace = []
        self.contacts = set()
        self.phase = "start"
        self.events = []
        self.n = 0
        self.peak = 0
        self.times = []
        self.B = B.copy()
        self.C = C.copy()
        self.r.move_joints(Q, 0.025, 0.15, self.tick)

    def tick(self):
        d = self.d
        self.n += 1
        if self.n % 20 == 0:
            self.trace.append(d.qpos.copy())
        g = d.contact.geom
        for i, j in g[self.robot[g].any(axis=1)]:
            if not self.robot[i]:
                i, j = j, i
            self.contacts.add((self.names[i], self.names[j]))
        self.peak = max(self.peak, float(np.max(abs(d.qvel[self.r.v]))))

    def step(self, phase, pos, yaw, gap, sec=None):
        r = self.r
        self.phase = phase
        if sec is None:
            dist = np.linalg.norm(pos - r.xyz)
            sec = max(
                0.19,
                1.88 * dist / 0.65,
                np.sqrt(5.78 * dist / 4),
                abs(r.gap - gap) * 14,
            )
        self.contacts = set()
        t = self.d.time
        r.move(pos, yaw, gap, sec, self.tick)
        e = dict(
            phase=phase,
            start=t,
            end=self.d.time,
            contacts=sorted(self.contacts),
            gap_mm=r.gap * 1000,
            tracking_mm=np.linalg.norm(pos - r.xyz) * 1000,
            clock=float(self.d.joint("clock_tilt").qpos[0]),
        )
        self.events.append(e)
        print(
            phase,
            round(self.d.time, 3),
            round(e["tracking_mm"], 2),
            round(e["gap_mm"], 2),
            round(e["clock"], 3),
            e["contacts"][:5],
            flush=True,
        )

    def truth(self):
        # Diagnostic only. Independent of vision and movement policy.
        out = {}
        for i, k in zip(self.ids, self.syms):
            p = B[:3, :3].T @ (self.d.xpos[i] - B[:3, 3])
            R = B[:3, :3].T @ self.d.xmat[i].reshape(3, 3)
            f, h = np.rint(p[:2] / a.PITCH + 3.5).astype(int)
            if not (0 <= f < 8 and 0 <= h < 8):
                continue
            s = chess.square_name(8 * h + f)
            if s in out:
                raise RuntimeError("two pieces on " + s)
            out[s] = dict(
                symbol=k,
                x=p[0],
                y=p[1],
                yaw=np.arctan2(R[1, 0], R[0, 0]),
                z=p[2],
                upright=R[2, 2],
            )
        return out

    def transfer(self, obs, s, dst, drop_z=0):
        o = obs[s]
        k = o["symbol"].lower()
        src = np.array([o["x"], o["y"]])
        dst = np.array(dst)
        yaw = np.arctan2(self.B[1, 0], self.B[0, 0])
        if k == "n":
            yaw += o["yaw"] + np.pi / 2
        yaw = np.pi + (yaw - np.pi / 2) % np.pi - np.pi / 2
        lift, near = clearance(src, dst, k, {i: v for i, v in obs.items() if i != s})
        g = a.GRASP[k]
        op = a.WIDTH[k] + 0.009
        cl = a.WIDTH[k] - 0.002

        def go(label, p, z, gap, dt=None):
            self.step(label, world(self.B, [*p, z]), yaw, gap, dt)

        go("approach", src, 0.117, op, 1.26)
        go("lower", src, g + o.get("z", 0), op)
        go("close", src, g + o.get("z", 0), cl, 0.24)
        go("lift", src, g + lift, cl)
        go("carry", dst, g + lift, cl)
        go("place", dst, g + drop_z + 0.002, cl)
        go("release", dst, g + drop_z + 0.002, op, 0.22)
        go("retract", dst, 0.117, op)
        return dict(
            source=s, destination=dst.tolist(), lift_mm=1000 * lift, obstacles=near
        )

    def clock(self, white):
        p = a.CLOCK_PRESS.copy()
        p[0] *= -0.79 if white else 0.79
        yaw = np.arctan2(B[1, 0], B[0, 0])
        gap = 0.002

        def go(label, z, t):
            self.step(label, world(self.C, [*p[:2], z]), yaw, gap, t)

        go("to_clock", 0.148, 1.55)
        go("above_button", p[2] + 0.016, 0.46)
        go("press", p[2] + 0.00465, 0.27)
        go("withdraw", p[2] + 0.025, 0.23)
        go("clear_clock", 0.15, 0.42)

    def home(self):
        self.contacts = set()
        self.r.move_joints(Q, 0.025, 1.45, self.tick)
        self.r.move_joints(Q, 0.025, 0.09, self.tick)
        self.events.append(
            dict(phase="home", end=self.d.time, contacts=sorted(self.contacts))
        )
        print("home", self.contacts, "peak", self.peak, flush=True)


if __name__ == "__main__":
    import sys

    t = time.time()
    r = Run()
    for i, u in enumerate(sys.argv[1:]):
        print(r.transfer(r.truth(), u[:2], xy(u[2:])))
        r.clock(i % 2 == 0)
        r.home()
        print(r.truth().get(u[2:]), time.time() - t, flush=True)
