"""Sorbonne UR10e + 2F140 in MuJoCo, SI, UR Base, radians.

arm_model.json is the calibrated model from sorbonne-env/assets/model.json.
The render shows the actual collision hulls. Only arm joint torques and the
single gripper motor are commanded. reset() is for initial placement only.
"""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

MODEL = json.loads(Path(__file__).with_name("arm_model.json").read_text())
LINKS = [b for b in MODEL["bodies"] if "index" in b]
FINGERS = [b for b in MODEL["bodies"] if "ratio" in b]
PAD_NAMES = ("left_inner_finger_pad", "right_inner_finger_pad")
# Geometry in tool0 coordinates from the closed-chain linkage.
CENTER = np.array(MODEL["bodies"][9]["p"])[0]
DEPTH = 0.029  # pad is 70 mm long, target 6 mm back from distal edge
PAD_HALF = 0.00375


def fmt(v):
    return " ".join("%.12g" % x for x in np.ravel(v))


def pose(b):
    return dict(pos=fmt(b["p"]), quat=fmt(np.roll(b["q"], 1)))


def section(root, tag):
    child = root.find(tag)
    return ET.SubElement(root, tag) if child is None else child


def add_arm(root):
    """Append the stand, all calibrated colliders, mechanism and actuators."""
    section(root, "compiler").set("angle", "radian")
    world, asset, act, eq, contact = (
        section(root, k)
        for k in ("worldbody", "asset", "actuator", "equality", "contact")
    )
    bodies = {None: world}
    for b in MODEL["bodies"]:
        node = bodies[b["name"]] = ET.SubElement(
            bodies[b["parent"]], "body", name=b["name"], **pose(b)
        )
        mass = b.get("inertia")
        if mass:
            I = np.array(mass["tensor"])
            ET.SubElement(
                node,
                "inertial",
                mass=str(mass["mass"]),
                pos=fmt(mass["com"]),
                fullinertia=fmt(I[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]),
            )
        if "axis" not in b:
            continue
        joint = b["joint"]
        arm = "index" in b
        ET.SubElement(
            node,
            "joint",
            name=joint,
            axis=fmt(b["axis"]),
            range=fmt(b["limits"]),
            limited="true",
            armature=".08" if arm else ".002",
            damping=".1" if arm else ".015",
            solreflimit=".004 1",
        )
        if arm or joint == "finger_joint":
            effort = b["effort"] if arm else 6.0
            ET.SubElement(
                act,
                "motor",
                name="drive_" + joint,
                joint=joint,
                ctrllimited="true",
                ctrlrange=fmt([-effort, effort]),
            )
        else:
            ET.SubElement(
                eq,
                "joint",
                joint1=joint,
                joint2="finger_joint",
                polycoef=fmt([0, b["ratio"], 0, 0, 0]),
                solref=".002 1",
                solimp=".999 .9999 .001",
            )
    # Preserve the source's same-mount exclusion list. Fixed camera colliders
    # are attached to their parent bodies, as in the original articulation.
    owner = {g["name"]: g["body"] for g in MODEL["attachments"]}
    pairs = {
        tuple(sorted((owner[a], owner[b])))
        for a, b in MODEL["ignored_self"]
        if owner[a] != owner[b]
    }
    for a, b in sorted(pairs):
        ET.SubElement(contact, "exclude", body1=a, body2=b)
    for g in MODEL["world"] + MODEL["attachments"]:
        name = g["name"]
        color = ".61 .64 .66 1"
        if "body" in g:
            color = (
                ".2 .24 .27 1"
                if "index"
                not in next(b for b in MODEL["bodies"] if b["name"] == g["body"])
                else ".56 .73 .83 1"
            )
        elif "panel" in name or "guard" in name:
            color = ".58 .74 .84 .16"
        elif name == "working_surface":
            color = ".64 .62 .57 1"
        kw = dict(name=name, mass="0", rgba=color, **pose(g))
        if "size" in g:
            kw.update(type="box", size=fmt(np.array(g["size"]) / 2))
        else:
            ET.SubElement(
                asset,
                "mesh",
                name="hull_" + name,
                vertex=fmt(g["vertices"]),
                inertia="shell",
            )
            kw.update(type="mesh", mesh="hull_" + name)
        if name in PAD_NAMES:
            kw.update(
                friction="1.1 .003 .00015",
                condim="6",
                priority="2",
                solref=".003 1",
                solimp=".98 .995 .0003",
                rgba=".085 .085 .09 1",
            )
        ET.SubElement(bodies[g.get("body")], "geom", **kw)
    return root


def linkage(angle):
    """Exact planar forward kinematics of the inner pad centre, in tool0."""
    b, c, d, e = (MODEL["bodies"][i] for i in (10, 11, 13, 14))
    r = Rotation.from_quat(b["q"]) * Rotation.from_rotvec([-angle, 0, 0])
    p = np.asarray(b["p"]) + r.apply(np.add(c["p"], d["p"]))
    p += (r * Rotation.from_quat(d["q"]) * Rotation.from_rotvec([angle, 0, 0])).apply(
        e["p"]
    )
    return -2 * (p[1] + PAD_HALF), p[2] + MODEL["bodies"][9]["p"][2] + DEPTH


ANGLES = np.linspace(MODEL["pre_angles"][-1], MODEL["pre_angles"][0], 257)
GAPS, ZOFF = np.array([linkage(a) for a in ANGLES]).T


class Arm:
    """Track smooth Cartesian paths using torque-limited inverse dynamics.

    xyz is 6 mm above the distal edges between the two inner pad faces.
    yaw sets the closing axis projected into the plane normal to normal.
    gap is the commanded unloaded spacing in metres. Call callback() after
    every physics step to log actual contact, images, or stop on collision.
    """

    def __init__(self, model, data, normal=(0, 0, 1)):
        self.m, self.d = m, d = model, data
        self.normal = np.asarray(normal, float) / np.linalg.norm(normal)
        self.ikd = mj.MjData(m)
        self.tool = m.body("tool0").id
        self.pads = [m.body(n).id for n in PAD_NAMES]
        self.q = np.array([m.jnt_qposadr[m.joint(b["joint"]).id] for b in LINKS])
        self.v = np.array([m.jnt_dofadr[m.joint(b["joint"]).id] for b in LINKS])
        self.u = np.array([m.actuator("drive_" + b["joint"]).id for b in LINKS])
        self.f = m.actuator("drive_finger_joint").id
        self.fj = d.joint("finger_joint")
        self.jp = np.zeros((3, m.nv))
        self.jr = self.jp.copy()
        self.acc = np.zeros(m.nv)
        self.tau = self.acc.copy()

    @property
    def xyz(self):
        return (
            self.d.xpos[self.pads].mean(0)
            + DEPTH * self.d.xmat[self.tool].reshape(3, 3)[:, 2]
        )

    @property
    def gap(self):
        a, b = self.d.xpos[self.pads]
        return np.linalg.norm(a - b) - 2 * PAD_HALF

    @property
    def T_world_tool(self):
        T = np.eye(4)
        T[:3, :3] = self.d.xmat[self.tool].reshape(3, 3)
        T[:3, 3] = self.d.xpos[self.tool]
        return T

    def _orientation(self, yaw):
        z = -self.normal
        y = np.cross(z, [np.cos(yaw), np.sin(yaw), 0])
        y /= np.linalg.norm(y)
        return np.column_stack((np.cross(y, z), y, z))

    def ik(self, xyz, yaw, gap, seed=None):
        return self._ik(xyz, self._orientation(yaw), gap, seed)

    def _ik(self, xyz, R, gap, seed):
        if not 0 <= gap <= GAPS[-1]:
            raise ValueError(f"gap {gap} outside linkage travel")
        p = np.asarray(xyz) - R @ [CENTER, 0, np.interp(gap, GAPS, ZOFF)]
        d, m = self.ikd, self.m
        q = np.array(MODEL["home"] if seed is None else seed, dtype=float)
        for _ in range(50):
            d.qpos[self.q] = q
            mj.mj_kinematics(m, d)
            err = np.r_[
                p - d.xpos[self.tool],
                Rotation.from_matrix(R @ d.xmat[self.tool].reshape(3, 3).T).as_rotvec(),
            ]
            if np.linalg.norm(err) < 1e-8:
                limits = np.array([b["limits"] for b in LINKS])
                if np.any((q < limits[:, 0]) | (q > limits[:, 1])):
                    raise ValueError(f"joint limit {q}")
                return q
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, self.jp, self.jr, self.tool)
            J = np.vstack((self.jp[:, self.v], self.jr[:, self.v]))
            dq = np.linalg.lstsq(J, err, rcond=1e-6)[0]
            q += dq / max(1, np.max(np.abs(dq)) / 0.45)
        raise ValueError(f"unreachable or singular target {xyz}, residual={err}")

    def reset(self, xyz, yaw, gap, seed=None):
        self.reset_joints(self.ik(xyz, yaw, gap, seed), gap)
        self.target = np.r_[xyz, yaw, gap]

    def reset_joints(self, q, gap):
        if not 0 <= gap <= GAPS[-1]:
            raise ValueError("gap outside linkage travel")
        self.cmd = np.array(q, float)
        self.target = None
        self.last_gap = gap
        self.d.qpos[self.q] = self.cmd
        self.d.qvel[self.v] = 0
        for b in FINGERS:
            j = self.d.joint(b["joint"])
            j.qpos[0] = b["ratio"] * np.interp(gap, GAPS, ANGLES)
            j.qvel[0] = 0
        mj.mj_forward(self.m, self.d)

    def _time(self, duration):
        m, d = self.m, self.d
        dt = m.opt.timestep
        n = max(1, round(duration / dt))
        t = np.linspace(0, n * dt, max(3, int(np.ceil(n * dt / 0.018)) + 1))
        s = t / t[-1]
        return t, np.arange(n) * dt, (s**3 * (10 + s * (-15 + 6 * s)))

    def move_joints(self, q, gap, duration, callback=None):
        q = np.asarray(q, float)
        lim = np.array([b["limits"] for b in LINKS])
        if np.any((q < lim[:, 0]) | (q > lim[:, 1])):
            raise ValueError("joint limit")
        t, ts, s = self._time(duration)
        qs = self.cmd + s[:, None] * (q - self.cmd)
        self._run(t, ts, qs, self.last_gap + s * (gap - self.last_gap), callback)
        self.target = None

    def move(self, xyz, yaw, gap, duration, callback=None):
        t, ts, s = self._time(duration)
        gaps = self.last_gap + s * (gap - self.last_gap)
        if self.target is None:
            self.ikd.qpos[self.q] = self.cmd
            mj.mj_kinematics(self.m, self.ikd)
            R0 = self.ikd.xmat[self.tool].reshape(3, 3).copy()
            start = self.ikd.xpos[self.tool] + R0 @ [
                CENTER,
                0,
                np.interp(self.last_gap, GAPS, ZOFF),
            ]
            delta = Rotation.from_matrix(self._orientation(yaw) @ R0.T).as_rotvec()
            Rs = Rotation.from_rotvec(s[:, None] * delta).as_matrix() @ R0
        else:
            start = self.target[:3]
            Rs = [
                self._orientation(y)
                for y in self.target[3] + s * (yaw - self.target[3])
            ]
        xs = start + s[:, None] * (np.asarray(xyz) - start)
        qs = [self.cmd]
        for x, R, g in zip(xs[1:], Rs[1:], gaps[1:]):
            qs.append(self._ik(x, R, g, qs[-1]))
        self._run(t, ts, qs, gaps, callback)
        self.target = np.r_[xyz, yaw, gap]

    def _run(self, t, ts, qs, gaps, callback):
        if np.min(gaps) < 0 or np.max(gaps) > GAPS[-1]:
            raise ValueError("gap outside linkage travel")
        m, d = self.m, self.d
        curve = CubicSpline(
            t, np.c_[qs, np.interp(gaps, GAPS, ANGLES)], bc_type="clamped"
        )
        v = self.v
        for q, qd, qdd in zip(curve(ts), curve(ts, 1), curve(ts, 2)):
            self.acc[v] = (
                qdd[:6] + 180 * (qd[:6] - d.qvel[v]) + 8100 * (q[:6] - d.qpos[self.q])
            )
            mj.mj_mulM(m, d, self.tau, self.acc)
            d.ctrl[self.u] = self.tau[v] + d.qfrc_bias[v]
            d.ctrl[self.f] = 170 * (q[6] - self.fj.qpos[0]) + 2.4 * (
                qd[6] - self.fj.qvel[0]
            )
            mj.mj_step(m, d)
            if callback is not None:
                callback()
        self.last_gap, self.cmd = gaps[-1], qs[-1]
