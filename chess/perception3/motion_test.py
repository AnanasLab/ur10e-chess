"""Use labelled multi-view projections to isolate the geometry/planner/physics interface."""

import json
import numpy as np
from simulate6 import Planner, common, Physical, pr, active, assess, cams
from data import clock_refs, project as proj, SYMS
from measure import clock, fuse
import chess, mujoco
from refiner import K, CLS


def one(uci):
    b = chess.Board()
    mv = chess.Move.from_uci(uci)
    sim = Physical(dict(pieces=common.initial(), stock=[]), True)
    mujoco.mj_forward(sim.m, sim.d)
    base = active.transforms(sim)
    T = active.camposes(sim, base)[0]["wrist"]
    if not active.overview(sim, common.B, T):
        raise ValueError("overview unreachable")
    if b.piece_at(mv.from_square).symbol().lower() == "n":
        xy = common.initial()[chess.square_name(mv.from_square)]
        T = active.camposes(sim, base)[0]["wrist"]
        if not active.pregrasp(sim, [xy["x"], xy["y"]], common.B, T):
            raise ValueError("pregrasp unreachable")
    # Accurate synthetic measurements isolate downstream errors. No network is used here.
    poses = active.camposes(sim, base)[0]
    views = []
    cl = []
    a = sim.tilt[0]
    R = np.eye(4)
    R[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    R[:3, 3] = [0, 0.024, 0.03991]
    for n, c0 in cams.items():
        c = dict(K=c0["K"], T_world_cam=poses[n])
        obs = []
        for o in sim.items():
            k = o["symbol"]
            p = np.zeros((K, 2))
            p[:3] = proj(c, o["T"], [[0, 0, 0], [-0.010, 0, 0.048], [0.016, 0, 0.048]])
            prob = np.eye(len(CLS))[CLS.index(k)]
            obs.append(dict(points=p, probs=prob, score=1.0))
        views.append((c, obs))
        p = np.zeros((K, 2))
        p[3:11] = proj(c, common.C, clock_refs())
        p[11:] = proj(c, common.C @ R, [[-0.036, 0, 0.008], [0.036, 0, 0.008]])
        cl.append((c, p, np.eye(3)[2]))
    d = fuse(views, common.B)
    d.update(clock(cl, common.B))
    if not d["white_turn"]:
        raise ValueError("wrong side on initial clock")
    plt = Planner()
    plt.start_q = sim.q.copy()
    _, plans = pr.plan_actions(plt, b, mv, d)
    result = assess(sim, plans, b, mv)
    return dict(
        move=uci,
        ok=result["ok"],
        clock_ok=result["clock_ok"],
        wrong=result["wrong"],
        contacts=result["contacts"],
        bad=result["bad"],
        move_s=result["sim_s"],
        camera_and_move_s=sim.d.time,
        peak_N=result["peak_N"],
    )


if __name__ == "__main__":
    from pathlib import Path
    import sys

    path = Path(sys.argv[1])
    rows = []
    for m in ["e2e4", "g1f3"]:
        try:
            r = one(m)
        except Exception as e:
            r = dict(move=m, error=repr(e))
        rows.append(r)
        path.write_text(common.dump(rows))
    print(common.dump(rows))
