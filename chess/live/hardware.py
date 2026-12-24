import json, math
from pathlib import Path
import numpy as np
from basketball_policy.model import (
    T,
    R,
    arm,
    box,
    convex,
    dist,
    fk,
    inv,
    obj,
    parts,
    transform,
    fingers,
    limits,
)
from basketball_policy.vision import check
from edges import Planner, WORLD_MARGIN
import clock_motion, flow
from functools import lru_cache

ROOT = Path(__file__).resolve().parent
load = lambda f: json.loads((ROOT / f).read_text())
home = load("home.json")
cal = load("pre.json")
mid = cal["lateral_mount_offset_mm"] * 0.001


def width(pre):
    return cal["table"][pre]["gap_mm"] * 0.001


def register(w):
    return min(range(227), key=lambda p: abs(width(p) - w))


@lru_cache(None)
def pads(pre):
    f = fingers(cal["table"][pre]["angle_rad"])
    for k in parts:
        f[k][0, 3] += mid
    return f


def tip(pre):
    return transform(
        pads(pre)["left_inner_finger_pad"], parts["left_inner_finger_pad"]
    )[:, 2].max()


class Plan(Planner):
    def __init__(self):
        super().__init__(home)
        self.scene.world = []
        for g in load("world.json"):
            m = T(R.from_quat(g["q"]).as_matrix(), g["p"])
            v = transform(
                m,
                (
                    np.array(g["vertices"])
                    if "vertices" in g
                    else box(np.array(g["size"]))
                ),
            )
            self.scene.world.append((g["name"], obj(convex(v), T()), v))
        self.scene.lo = np.array([p.min(0) for _, _, p in self.scene.world])
        self.scene.hi = np.array([p.max(0) for _, _, p in self.scene.world])

    def sample(self, q, phase):
        f, frames, j = fk(q)
        returning = phase in ("joint_return", "clear_table", "return")
        check(
            np.all((q > limits[:, 0] + 0.03) & (q < limits[:, 1] - 0.03))
            and (
                phase == "joint_return"
                or np.linalg.svd(j, compute_uv=False)[-1] > 0.032
            ),
            "joint range or singularity",
        )
        poses = dict(zip(arm, frames))
        poses.update({k: f @ v for k, v in pads(self.pre).items() if k in parts})
        poses.update(spacer=f, camera=f, bracket=f, shoulder_camera=frames[1])
        known = []
        best = 0.06
        for k, m in poses.items():
            g, v = self.scene.shapes[k]
            o = obj(g, m)
            p = transform(m, v)
            if returning:
                self.check_table(k, p, phase)
            lo = p.min(0)
            hi = p.max(0)
            if k != "base_link":
                best = min(
                    best, self.scene.world_gap(k, o, lo, hi, margin=WORLD_MARGIN)
                )
            group = arm.index(k) if k in arm else (1 if k == "shoulder_camera" else 7)
            for key, b, l, h, other in known:
                if abs(group - other) <= 1 or np.any(
                    (lo > h + 0.012) | (hi < l - 0.012)
                ):
                    continue
                d = dist(o, b)
                check(d >= 0.010, f"self {k}/{key}")
                best = min(best, d)
            known.append((k, o, lo, hi, group))
        return best

    def make(self, job, previous=None, *, start_q=None):
        B = np.array(job["B"])
        N = B[:3, 2]
        x = B[:3, 0]
        start = self.q if start_q is None else np.asarray(start_q)
        q = start.copy() if previous is None else previous["edges"][-1]["q"][-1].copy()
        initial_gap = None if previous is None else previous["job"]["open"]
        es = []

        def go(label, goal):
            nonlocal q
            if not es and initial_gap is not None:
                target_gap = self.pre
                for gap_setting in range(
                    min(initial_gap, target_gap), max(initial_gap, target_gap) + 1
                ):
                    self.pre = gap_setting
                    self.sample(q, "jaw")
                self.pre = target_gap
            e = self.edge(q, goal, label)
            e["pre"] = self.pre
            es.append(e)
            q = e["q"][-1]

        def target(p, z):
            return (
                T(
                    np.c_[x, np.cross(-N, x), -N],
                    np.array(p) + N * (tip(opened) + z) - x * mid,
                )
                @ self.offset
            )

        if job["kind"] == "press":
            self.pre = opened = 218
            if previous and previous["job"].get("defer"):
                self.pre = initial_gap
                job["depart_from"] = previous["job"]["dst"]
                go("depart", np.asarray(previous["exit"]))
            point = job["point"]
            go("high", target(point, clock_motion.READY))
            for gap in range(min(self.pre, opened), max(self.pre, opened) + 1):
                self.pre = gap
                self.sample(q, "jaw")
            self.pre = opened
            top = q.copy()
            go(
                "press",
                target(point, -clock_motion.DEPTH),
            )
            q = top
            go("home", self.home)
        else:
            k = job["symbol"].lower()
            w = job["width"]
            opened = 192 if k == "p" else register(w + 0.009)
            closed = 208 if k == "p" else register(max(0.001, w - 0.006))
            if k == "n":
                a = job["yaw"] + np.pi / 2
                a = (a + np.pi / 2) % np.pi - np.pi / 2
                x = B[:3, :2] @ [np.cos(a), np.sin(a)]
            self.pre = opened
            src = np.array(job["src"])
            dst = np.array(job["dst"])
            h = job["grasp"] - 0.00847
            high = job["high"]
            if previous and previous["job"].get("defer"):
                if initial_gap != opened:
                    raise ValueError("jaw change before withdrawal")
                job["depart_from"] = previous["job"]["dst"]
                go("depart", np.asarray(previous["exit"]))
            # After the close-up, correct yaw while descending through free
            # space above even the king. Finish vertically at the new grasp.
            go("above", target(src, 0.120 if job.get("refined") else 0.140))
            go("lower", target(src, h))
            self.pre = register(w)
            go("lift", target(src, h + high - job["sz"]))
            if job.get("turn_deg"):
                # Rotate the grasp during the elevated transfer.
                from scipy.spatial.transform import Rotation
                x = Rotation.from_rotvec(N * np.deg2rad(job["turn_deg"])).apply(x)
            go("carry", target(dst, h + high - job["dz"]))
            go("place", target(dst, h + 0.002))
            self.pre = opened
            exit_pose = target(dst, 0.145)
            if not job.get("defer"):
                go("withdraw", exit_pose)
            job.update(open=opened, close=closed)
        if job["kind"] == "press":
            check(max(abs(q - self.q)) < 0.001, "return pose")
            es = [
                flow.join(self, es[:-2], "high"),
                es[-2],
                flow.join(self, [es[-1]], "home"),
            ]
            return dict(job=job, edges=es, initial_gap=initial_gap)
        split = next(i for i, e in enumerate(es) if e["phase"] == "lift")
        approach = es[:split]
        blocks = []
        if job.get("inspect"):
            blocks.append(flow.join(self, approach[:-1], "inspect"))
            approach = approach[-1:]
        blocks += [
            flow.join(self, approach, "lower"),
            flow.join(self, es[split : split + 3], "place"),
        ]
        if not job.get("defer"):
            blocks.append(flow.join(self, es[-1:], "withdraw"))
        return dict(job=job, edges=blocks, initial_gap=initial_gap, exit=exit_pose)
