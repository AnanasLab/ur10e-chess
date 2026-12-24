"""Screen candidate grasps cheaply. Full planner and audit still check every selected path."""

from common import *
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


def candidates(action, d):
    j, seen, s, dst, z = action
    k = j["symbol"].lower()
    if k in "qk":
        j["width"] = 0.027
    f = Fit(seen, s, j)

    def xyz(p):
        return (p - d["B"][:3, 3]) @ d["B"][:3, :3]

    angles = [0, -90, 90, -45, 45, -65, 65, -30, 30, -15, 15, -75, 75, -55, 55, -35, 35]
    if k == "n":
        angles = [np.rad2deg((j["yaw"] + np.pi) % np.pi - np.pi / 2)]
    angles = [a for a in angles if f.clear(xyz(j["src"]), np.deg2rad(a), False)]
    for r in ([0] if z < 0 else [0, 0.004, 0.007, 0.010, 0.013]):
        for t in np.arange(1 if r == 0 else 16) * np.pi / 8:
            offset = r * np.array([np.cos(t), np.sin(t)])
            for deg in angles:
                if f.clear(xyz(j["dst"]) + np.r_[offset, 0], np.deg2rad(deg), True):
                    yield (deg if k != "n" else 0), offset


if __name__ == "__main__":
    import real_plan, link

    for i in [12, 13, 14, 16, 25, 35, 51, 52]:
        b, ref = list(references())[i]
        d = link.load(W / f"ref{i:02}-metric.json")
        for action in real_plan.transfers(b, moves[i], d):
            print(i, action[2], next(candidates(action, d), None))
