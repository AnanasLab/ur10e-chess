"""Screen candidate grasps cheaply. Full planner and audit still check every selected path."""

from scene import *
import envelopes as env
from real_plan import cal


def reg(w):
    return min(range(227), key=lambda p: abs(cal[p]["gap_mm"] * 0.001 - w))


class Fit:
    def __init__(self, seen, s, job):
        root = arm.add_arm(ET.Element("mujoco"))
        w = root.find("worldbody")
        tool = w.find(".//body[@name='tool0']")
        for child in list(w):
            w.remove(child)
        for key in ["actuator", "equality", "contact"]:
            root.remove(root.find(key))
        tool.set("pos", "0 0 0")
        tool.set("quat", "1 0 0 0")
        ET.SubElement(tool, "freejoint")
        w.append(tool)
        for i, (key, o) in enumerate(seen.items()):
            if key != s:
                env.piece(
                    root,
                    "obs" + str(i),
                    o["symbol"],
                    local(o["x"], o["y"], o.get("z", 0), o.get("yaw", 0)),
                    True,
                )
        self.m = m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.d = d = mj.MjData(m)
        self.obs = np.array([m.body(i).name.startswith("obs") for i in m.geom_bodyid])
        self.open = 192 if job["symbol"].lower() == "p" else reg(job["width"] + 0.009)
        self.closed = reg(job["width"])
        self.setjaw(self.open)
        mj.mj_forward(m, d)
        pad = d.geom(arm.PAD_NAMES[0])
        self.tip = (
            pad.xpos[2] + abs(pad.xmat.reshape(3, 3)[2]) @ m.geom(arm.PAD_NAMES[0]).size
        )
        self.h = job["grasp"] - 0.00847 + self.tip
        self.j = job

    def setjaw(self, p):
        for b in arm.FINGERS:
            self.d.joint(b["joint"]).qpos[0] = cal[p]["angle_rad"] * b["ratio"]

    def clear(self, point, angle, drop):
        t = local(*point, angle) @ local(-arm.CENTER, 0, self.h + 0.002 * drop)
        t[:3, 1:3] *= -1
        self.d.qpos[3:7] = np.roll(Rotation.from_matrix(t[:3, :3]).as_quat(), 1)
        for pre in (self.open, self.closed):
            self.setjaw(pre)
            for z in (0, 0.006, 0.014, 0.025, 0.040, 0.060):
                self.d.qpos[:3] = t[:3, 3] + [0, 0, z]
                mj.mj_fwdPosition(self.m, self.d)
                if self.obs[self.d.contact.geom].any():
                    return False
        return True


def turned(action, board, pickup, turn):
    """The fingers rotate about the measured base and release centre."""
    job, seen, s, dst, z = action
    j = dict(
        job,
        B=board @ local(0, 0, 0, np.deg2rad(pickup)),
        axis_deg=pickup,
        turn_deg=turn,
    )
    return j, seen, s, dst, z


def options(action, board):
    """Choose feasible pickup and drop axes independently, keeping a transverse grip on knights."""
    j, seen, s, dst, z = action
    f = Fit(seen, s, j)

    def xyz(p):
        return (p - board[:3, 3]) @ board[:3, :3]

    knight = j["symbol"].lower() == "n"
    base = float(np.rad2deg((j["yaw"] + np.pi) % np.pi - np.pi / 2)) if knight else 0.0
    axes = [0, -90, 90, -45, 45, -65, 65, -30, 30, -15, 15, -75, 75, -55, 55, -35, 35]
    picks = [
        p
        for p in ([0, -15, 15, -10, 10, -5, 5] if knight else axes)
        if f.clear(xyz(j["src"]), np.deg2rad(base + p), False)
    ]

    def preference(pair):
        p, t = pair
        if not knight:
            return (abs(t - p),)
        # Diagonal jaws pass between adjacent ranks and files. Leave the
        # head aligned for a future transverse grip even if neighbours move.
        diagonal = abs((base + t - p) % 90 - 45) if z >= 0 else 0
        return (abs(p), round(diagonal, 6), abs(t - p))

    pairs = sorted(
        (
            (p, t)
            for p in picks
            for t in (axes if not knight else [p + v for v in range(-180, 181, 15)])
        ),
        key=preference,
    )
    clear = {}
    for p, t in pairs:
        opt = turned(action, board, p, t - p)
        key = t
        if key not in clear:
            clear[key] = f.clear(xyz(opt[0]["dst"]), np.deg2rad(base + t), True)
        if clear[key]:
            yield opt


def placed(action):
    j, seen, s, dst, z = action
    return dict(
        seen[s],
        x=dst[0],
        y=dst[1],
        z=z,
        yaw=seen[s].get("yaw", 0.0) + np.deg2rad(j.get("turn_deg", 0)),
    )


def propagate(action, rest):
    o = placed(action)
    for _, seen, _, _, _ in rest:
        for key, v in list(seen.items()):
            if (
                v["symbol"] == o["symbol"]
                and np.hypot(v["x"] - o["x"], v["y"] - o["y"]) < 1e-6
            ):
                seen[key] = o
