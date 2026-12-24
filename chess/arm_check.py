"""Isolated contact benchmark. Known targets, no vision or chess engine.

One movable piece on the surveyed board. A fixed 120 mm translation isolates
the effect of shape. The same 1 mm source error is injected along both board
axes in two additional runs. The target remains the true destination.
"""

import json
from pathlib import Path
import numpy as np
import chess
import mujoco as mj
import scene
import arm
import assets


def trial(kind, error_mm):
    board = chess.Board.empty()
    board.set_piece_at(chess.D4, chess.Piece.from_symbol(kind))
    m, d, r, _ = scene.build(fen=board.fen())
    T = scene.B
    body = d.body("man_d4")
    xy = scene.xy("d4")
    src = xy + error_mm * 0.001
    dst = xy + [0.12, 0]
    z = assets.GRASP[kind]
    yaw = np.arctan2(T[1, 0], T[0, 0])
    width = assets.WIDTH[kind]
    opened = width + 0.009
    closed = width - 0.002

    def goal(pos, h):
        return scene.world(T, np.r_[pos, z + h])

    r.reset(goal(src, 0.09), yaw, opened)
    pads = {m.geom(name).id for name in arm.PAD_NAMES}
    piece = set(np.flatnonzero(m.geom_bodyid == body.id))
    bilateral = 0
    peak = -np.inf
    unexpected = set()
    robot = {m.geom(g["name"]).id for g in arm.MODEL["attachments"]}

    def observe():
        nonlocal bilateral, peak
        touched = set()
        for contact in d.contact:
            pair = set(contact.geom)
            if pair & piece and pair & pads:
                touched.update(pair & pads)
            elif pair & robot:
                unexpected.add(tuple(sorted(m.geom(i).name for i in pair)))
        if touched == pads:
            bilateral += 1
        peak = max(peak, float((body.xpos - T[:3, 3]) @ scene.N))

    for pos, h, gap, duration in [
        (src, 0, opened, 0.65),
        (src, 0, closed, 0.23),
        (src, 0.09, closed, 0.65),
        (dst, 0.09, closed, 0.80),
        (dst, 0.002, closed, 0.65),
        (dst, 0.002, opened, 0.22),
        (dst, 0.09, opened, 0.65),
    ]:
        r.move(goal(pos, h), yaw, gap, duration, observe)
    mj.mj_forward(m, d)
    landing = T[:3, :3].T @ (body.xpos - T[:3, 3])
    error = float(np.linalg.norm(landing[:2] - dst) * 1000)
    upright = float(body.xmat.reshape(3, 3)[:, 2] @ scene.N)
    ok = bool(
        peak > 0.085
        and bilateral > 0
        and error < 5
        and abs(landing[2]) < 0.001
        and upright > 0.995
        and not unexpected
    )
    return dict(
        piece=kind,
        source_error_per_axis_mm=error_mm,
        success=ok,
        peak_mm=peak * 1000,
        both_pads_s=bilateral * m.opt.timestep,
        landing_error_mm=error,
        base_z_mm=landing[2] * 1000,
        up_dot=upright,
        unintended_robot_contacts=sorted(unexpected),
        sim_s=float(d.time),
    )


if __name__ == "__main__":
    rows = []
    for e in [0, -1, 1]:
        for k in "pnbrqk":
            rows.append(trial(k, e))
            print(json.dumps(rows[-1]), flush=True)
    Path(__file__).with_name("arm_check.json").write_text(
        json.dumps(
            dict(mujoco=mj.__version__, description=__doc__, trials=rows), indent=2
        )
        + "\n"
    )
