"""Move the *simulated* wrist using joint telemetry, IK and MuJoCo collision geometry."""

import sys, numpy as np, mujoco as mj
from scenes import ROOT, cams, pose

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "variable/v2"))
import arm
from turn_view import targets


def transforms(sim):
    names = [b["name"] for b in arm.MODEL["bodies"]] + ["tool0"]
    result = {}
    for n in names:
        body = sim.d.body(n)
        T = np.eye(4)
        T[:3, 3] = body.xpos
        T[:3, :3] = body.xmat.reshape(3, 3)
        result[n] = T
    return result


def camposes(sim, home):
    now = transforms(sim)
    delta = {n: now[n] @ np.linalg.inv(H) for n, H in home.items()}
    return {
        name: delta.get(c["parent"], np.eye(4)) @ np.array(c["T"])
        for name, c in cams.items()
    }, delta


def go(sim, targets, T_current):
    # Solve on a copy of dynamic state. Endpoints and the connecting swept motion
    # are tested against actual scene colliders, including shaft and fingertip.
    init = sim.d.qpos[sim.r.q].copy()
    m = sim.m
    d = mj.MjData(m)
    d.qpos[:] = sim.d.qpos
    d.qvel[:] = sim.d.qvel
    mj.mj_forward(m, d)
    solver = arm.Arm(m, d)
    gap = sim.r.gap
    rel = np.linalg.inv(sim.r.T_world_tool) @ T_current
    pad = [arm.CENTER, 0, np.interp(gap, arm.GAPS, arm.ZOFF)]
    mask = m.body_rootid[m.geom_bodyid] == m.body("base_link").id
    for target in targets:
        t = target @ np.linalg.inv(rel)
        R = t[:3, :3]
        try:
            q = solver._ik(t[:3, 3] + R @ pad, R, gap, init)
        except ValueError:
            continue
        for frac in np.linspace(
            0, 1, max(2, int(np.linalg.norm(q - init) / 0.008) + 2)
        ):
            d.qpos[solver.q] = init + (q - init) * frac
            mj.mj_forward(m, d)
            if np.any(mask[d.contact.geom]):
                break
        else:
            duration = max(0.65, np.max(abs(q - init)) * 2.2)
            n = max(5, int(duration / m.opt.timestep))
            u = np.linspace(0, 1, n)
            f = u**3 * (10 + u * (-15 + 6 * u))
            sim.approach = False
            sim.collisions = set()
            sim.early = set()
            sim.held = None
            sim.run(init + (q - init) * f[:, None], np.full(n, sim.r.fj.qpos[0]))
            if sim.contacts or sim.collisions:
                raise ValueError("contact during active observation")
            return True
    return False


def overview(sim, B, current):
    return go(sim, targets(B, current, "overview"), current)


def alternate(sim, B, current):
    return go(sim, targets(B, current, "alternate"), current)


def pregrasp(sim, xy, B, current):
    return go(sim, targets(B, current, "knight", xy), current)
