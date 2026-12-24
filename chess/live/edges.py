from collections import Counter
import numpy as np
from basketball_policy.model import (
    T,
    R,
    pose,
    vec,
    fk,
    ik,
    inv,
    transform,
    pad,
    angle,
    Scene,
    convex,
    obj,
    dist,
    error,
)
from basketball_policy.vision import check, inside, height, normal, plane

from speed import profile

from basketball_policy.limits import GRASP_WIDTH, GRASP_REGISTER, MAX_PAD_OVERLAP

OPEN = 0.140


def mix(a, b, t):
    return T(
        R.from_rotvec(
            t * R.from_matrix(b[:3, :3] @ a[:3, :3].T).as_rotvec()
        ).as_matrix()
        @ a[:3, :3],
        a[:3, 3] * (1 - t) + b[:3, 3] * t,
    )


def length(a, b):
    e = error(a, b)
    return np.linalg.norm(e[:3]) + 0.25 * np.linalg.norm(e[3:])


# Monitored TCP error plus half the nominal sample spacing.
SAMPLE_STEP = 0.004
WORLD_MARGIN = 0.003 + SAMPLE_STEP / 2


def camera_clearance(scene, start, goal, offset):
    """Bound the rotating camera and bracket between samples, including arc sag."""
    theta = np.linalg.norm(R.from_matrix(goal[:3, :3] @ start[:3, :3].T).as_rotvec())
    n = max(1, int(np.ceil(theta / np.deg2rad(5))))
    best = float("inf")
    for part in ("camera", "bracket"):
        local = transform(inv(offset), scene.shapes[part][1])
        sag = np.linalg.norm(local, axis=1).max() * (theta / n) ** 2 / 8
        prev = transform(start, local)
        for i in range(1, n + 1):
            nxt = transform(mix(start, goal, i / n), local)
            hull = obj(convex(np.vstack([prev, nxt])), T())
            for name, obstacle, _ in scene.world:
                gap = dist(hull, obstacle) - sag
                check(gap >= WORLD_MARGIN, f"swept {part}/{name} {gap*1000:.1f} mm")
                best = min(best, gap)
            prev = nxt
    return best


class Planner:
    def __init__(self, home):
        self.scene = Scene()
        self.q = np.array(home["q"])
        self.offset = pose(home["offset"])
        self.home = self.tcp(self.q)

    def tcp(self, q):
        return fk(q)[0] @ self.offset

    def edge(self, q, goal, phase):
        start = self.tcp(q)
        swept = camera_clearance(self.scene, start, goal, self.offset)
        qs = [q]
        clear = self.sample(q, phase)
        n = max(1, int(np.ceil(length(start, goal) / SAMPLE_STEP)))
        t = 0.0
        dt = 1 / n
        while t < 1 - 1e-10:
            u = min(1.0, t + dt)
            m = mix(start, goal, u)
            v = ik(m @ inv(self.offset), qs[-1])
            if max(abs(v - qs[-1])) > 0.009:
                dt /= 2
                check(dt > 1e-6, "IK discontinuity")
                continue
            clear = min(clear, self.sample(v, phase))
            qs.append(v)
            t = u
            dt = min(dt * 2, 1 / n)
        qs = np.array(qs)
        dist = length(start, goal)
        # UR movel ignores v when t is nonzero. Use speed mode and
        # limit the worst sampled joint derivative along the TCP segment.
        ds = np.linalg.norm(goal[:3, 3] - start[:3, 3])
        check(ds > 1e-5, "pure rotation requires a separate timed trajectory")
        points = np.array([self.tcp(v)[:3, 3] for v in qs])
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        slope = np.max(np.abs(np.diff(qs, axis=0)) / np.maximum(steps[:, None], 1e-10))
        return profile(
            dict(
                phase=phase,
                start=vec(start),
                goal=vec(goal),
                q=qs,
                slope=slope,
                clearance=min(clear, swept),
            )
        )
