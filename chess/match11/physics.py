from common import *
import envelopes as env
from real_plan import cal
from scipy.interpolate import CubicSpline
from functools import lru_cache

DT = 0.002


@lru_cache(None)
def model():
    root = ET.fromstring(
        '<mujoco><compiler angle="radian"/><option timestep=".002" integrator="implicitfast" cone="elliptic" impratio="10" iterations="25"><flag sleep="enable"/></option></mujoco>'
    )
    arm.add_arm(root)
    a.add_board(root, B)
    env.clock(root, C)
    spec = json.loads((a.DIR / "shapes.json").read_text())
    for s, o in initial().items():
        k = o["symbol"].lower()
        env.piece(root, s, k, B @ local(o["x"], o["y"], 0, o["yaw"]), False)
        b = root.find(f".//body[@name='{s}']")
        ET.SubElement(b, "inertial", **spec[k]["inertia"])
        # A flat cylindrical base gives multiple support contacts on the board.
        for g in b.findall("geom"):
            g.set("friction", ".5 .0004 .0001")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Sim:
    def __init__(self, ref, white):
        self.m = m = model()
        self.d = d = mj.MjData(m)
        self.r = arm.Arm(m, d, N)
        self.ids = {s: o["symbol"] for s, o in initial().items()}
        pool = list(self.ids)
        for o in list(ref["pieces"].values()) + ref["stock"]:
            s = next(s for s in pool if self.ids[s] == o["symbol"])
            pool.remove(s)
            T = B @ local(o["x"], o["y"], o.get("z", 0) + 0.0001, o.get("yaw", 0))
            d.joint(s + "_free").qpos[:] = np.r_[
                T[:3, 3], np.roll(Rotation.from_matrix(T[:3, :3]).as_quat(), 1)
            ]
        self.tilt = d.joint("clock_tilt").qpos
        self.tilt[0] = 0.0751 if white else -0.0751
        self.q = np.array(json.loads((ROOT / "live/home.json").read_text())["q"])
        self.pre = 192
        self.r.reset_joints(self.q, cal[self.pre]["gap_mm"] / 1000)
        self.bodies = np.array([m.body(i).name for i in m.geom_bodyid])
        self.robot = np.isin(self.bodies, [b["name"] for b in arm.MODEL["bodies"]])
        self.trace = []
        self.contacts = set()
        self.force = 0
        self.held = None
        self.maxerr = 0

    def items(self):
        out = []
        for s, k in self.ids.items():
            t = np.eye(4)
            t[:3, 3] = self.d.body(s).xpos
            t[:3, :3] = self.d.body(s).xmat.reshape(3, 3)
            out.append(dict(symbol=k, T=t))
        return out

    def truth(self):
        pieces = {}
        bad = []
        stock = []
        for o in self.items():
            t = np.linalg.inv(B) @ o["T"]
            x, y, z = t[:3, 3]
            k = o["symbol"]
            if t[2, 2] < 0.96:
                bad.append("tilted " + k)
            if abs(x) > 0.21625 or abs(y) > 0.21:
                stock.append(k)
                if abs(z + 0.03) > 0.005:
                    bad.append("off table " + k)
                continue
            ij = np.rint([x, y] / a.PITCH + 3.5).astype(int)
            if np.any((ij < 0) | (ij > 7)) or abs(z) > 0.005:
                bad.append("off grid " + k)
                continue
            s = chess.square_name(chess.square(*ij))
            if s in pieces:
                bad.append("overlap " + s)
            pieces[s] = dict(symbol=k, x=x, y=y)
        return pieces, bad, stock

    def step(self, q, v, acc, angle, rate, press=False):
        m, d, r = self.m, self.d, self.r
        r.acc[r.v] = acc + 180 * (v - d.qvel[r.v]) + 8100 * (q - d.qpos[r.q])
        mj.mj_mulM(m, d, r.tau, r.acc)
        d.ctrl[r.u] = r.tau[r.v] + d.qfrc_bias[r.v]
        d.ctrl[r.f] = 170 * (angle - r.fj.qpos[0]) + 2.4 * (rate - r.fj.qvel[0])
        mj.mj_step(m, d)
        self.maxerr = max(self.maxerr, float(np.max(abs(q - d.qpos[r.q]))))
        if round(d.time / DT) % 20 == 0:
            self.trace.append(d.qpos.copy())
        g = d.contact.geom
        force = 0
        for i in np.flatnonzero(self.robot[g].any(axis=1)):
            u, w = g[i]
            if not self.robot[u]:
                u, w = w, u
            other = self.bodies[w]
            if press and other == "rocker":
                f = np.empty(6)
                mj.mj_contactForce(m, d, int(i), f)
                force += f[0]
            elif other != self.held or self.bodies[u] not in arm.PAD_NAMES:
                if (
                    hasattr(self, "early")
                    and self.approach
                    and other == self.next
                    and self.bodies[u] in arm.PAD_NAMES
                ):
                    self.early.add(other)
                else:
                    self.contacts.add((self.bodies[u], other))
        self.force = max(self.force, force)
        return force

    def run(self, qs, angles):
        v = np.gradient(qs, DT, axis=0)
        acc = np.gradient(v, DT, axis=0)
        for q, dq, ddq, a0, da in zip(qs, v, acc, angles, np.gradient(angles, DT)):
            self.step(q, dq, ddq, a0, da)
        self.q = qs[-1].copy()

    def jaw(self, pre):
        if pre == self.pre:
            return
        # Duration includes the stationary Robotiq command and acknowledgement.
        t = np.arange(0, 1.10, DT)
        u = np.clip((t - 0.18) / 0.55, 0, 1)
        u = u * u * (3 - 2 * u)
        self.run(
            np.tile(self.q, (len(t), 1)),
            cal[self.pre]["angle_rad"] * (1 - u) + cal[pre]["angle_rad"] * u,
        )
        self.pre = pre

    def stroke(self, e):
        qs = np.array(e["q"])
        length = np.linalg.norm(np.subtract(e["goal"][:3], e["start"][:3]))
        curve = CubicSpline(np.linspace(0, length, len(qs)), qs)
        angle = cal[self.pre]["angle_rad"]
        x = speed = 0.0
        hit = False
        for i in range(2500):
            target = (
                -min(e["speed"], 0.25, np.sqrt(1.2 * x))
                if hit
                else min(0.05, e["speed"], np.sqrt(1.2 * (length - x)))
            )
            prev = speed
            speed += np.clip(target - speed, -0.6 * DT, 0.6 * DT)
            x = np.clip(x + speed * DT, 0, length)
            force = self.step(
                curve(x),
                curve(x, 1) * speed,
                curve(x, 1) * (speed - prev) / DT + curve(x, 2) * speed**2,
                angle,
                0,
                True,
            )
            hit |= force >= 6 or x >= length - 1e-6
            if hit and x < 1e-6:
                break
        self.q = qs[0].copy()

    def execute(self, plans):
        self.contacts = set()
        self.force = 0
        self.maxerr = 0
        self.trace = []
        start = self.d.time
        for p in plans:
            j = p["job"]
            for e in p["edges"]:
                phase = e["phase"]
                self.approach = phase == "lower"
                if phase == "press":
                    self.stroke(e)
                    continue
                if phase == "lower":
                    self.next = min(
                        self.ids,
                        key=lambda s: np.linalg.norm(self.d.body(s).xpos - j["src"]),
                    )
                    self.jaw(j["open"])
                q = np.array(e["q"])
                t = np.arange(len(q)) * e["dt"]
                path = CubicSpline(t, q, bc_type="clamped")(
                    np.minimum(np.arange(0, e["seconds"], DT), t[-1])
                )
                self.run(path, np.full(len(path), cal[self.pre]["angle_rad"]))
                if phase == "lower":
                    self.held = self.next
                    self.jaw(j["close"])
                if phase == "place":
                    self.jaw(j["open"])
                if phase == "high":
                    self.held = None
                    self.jaw(218)
        pieces, bad, stock = self.truth()
        return dict(
            sim_s=self.d.time - start,
            tilt=float(self.tilt[0]),
            peak_N=self.force,
            contacts=sorted(self.contacts),
            joint_error_rad=self.maxerr,
            pieces=pieces,
            bad=bad,
            stock=stock,
        )
