"""Measure knight transfers at different headings with known poses and neighbours."""

import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import chess
import mujoco as mj
import scene
import arm
import assets


def trial(
    degrees, ring=False, err=0, opened=0.019, closed=0.008, height=None, offset=0.0
):
    if ring:
        board = chess.Board.empty()
        for sq, p in zip("c3 d3 e3 c4 d4 e4 c5 d5 e5".split(), "pbrqNkbnp"):
            board.set_piece_at(chess.parse_square(sq), chess.Piece.from_symbol(p))
        start, finish = "d4", "f5"
    else:
        board = chess.Board()
        start, finish = "g1", "f3"
    m, d, r, men = scene.build(fen=board.fen())
    T = scene.B
    body = d.body("man_" + start)
    theta = np.deg2rad(90 + degrees)
    R = T[:3, :3] @ Rotation.from_euler("z", theta).as_matrix()
    d.joint("man_" + start + "_free").qpos[3:] = np.roll(
        Rotation.from_matrix(R).as_quat(), 1
    )
    grasp = theta + np.deg2rad(err)
    direction = np.array([np.cos(grasp), np.sin(grasp)])
    xy = scene.xy(start)
    dst = scene.xy(finish)
    reach = offset * direction
    z = assets.GRASP["n"] if height is None else height
    axis = T[:3, :2] @ [direction[1], -direction[0]]
    yaw = np.arctan2(axis[1], axis[0]) % np.pi
    if yaw < np.pi / 2:
        yaw += np.pi

    def goal(pos, h):
        return scene.world(T, np.r_[pos + reach, z + h])

    r.reset(goal(xy, 0.096), yaw, opened)
    pads = {m.geom(name).id for name in arm.PAD_NAMES}
    piece = set(np.flatnonzero(m.geom_bodyid == body.id))
    others = np.array([m.body(k).id for k in men if k != "man_" + start])
    orig = d.xpos[others].copy()
    bilateral = 0
    peak = -np.inf
    unexpected = set()
    robot = {m.geom(g["name"]).id for g in arm.MODEL["attachments"]}

    def observe():
        nonlocal bilateral, peak
        pairs = d.contact.geom
        touched = set()
        # The static board supports all pieces, so only inspect contacts with the robot.
        for pair in pairs[robot_mask[pairs].any(axis=1)]:
            pair = set(pair)
            if pair & piece and pair & pads:
                touched.update(pair & pads)
            else:
                unexpected.add(tuple(sorted(m.geom(i).name for i in pair)))
        if touched == pads:
            bilateral += 1
        peak = max(peak, float((body.xpos - T[:3, 3]) @ scene.N))

    robot_mask = np.zeros(m.ngeom, bool)
    robot_mask[list(robot)] = True
    for pos, h, gap, duration in [
        (xy, 0, opened, 0.65),
        (xy, 0, closed, 0.23),
        (xy, 0.096, closed, 0.65),
        (dst, 0.096, closed, 0.80),
        (dst, 0.002, closed, 0.65),
        (dst, 0.002, opened, 0.22),
        (dst, 0.096, opened, 0.65),
    ]:
        r.move(goal(pos, h), yaw, gap, duration, observe)
    mj.mj_forward(m, d)
    landing = T[:3, :3].T @ (body.xpos - T[:3, 3])
    error = float(np.linalg.norm(landing[:2] - dst) * 1000)
    upright = float(body.xmat.reshape(3, 3)[:, 2] @ scene.N)
    turn = Rotation.from_matrix(R.T @ body.xmat.reshape(3, 3)).as_euler(
        "ZYX", degrees=True
    )[0]
    drift = float(np.linalg.norm(d.xpos[others] - orig, axis=1).max() * 1000)
    ok = bool(
        peak > 0.085
        and bilateral > 0
        and error < 5
        and abs(landing[2]) < 0.001
        and upright > 0.995
        and drift < 1
        and not unexpected
    )
    return dict(
        layout="ring" if ring else "start",
        heading_from_forward_deg=degrees,
        yaw_estimation_error_deg=err,
        success=ok,
        peak_mm=peak * 1000,
        both_pads_s=bilateral * m.opt.timestep,
        landing_error_mm=error,
        yaw_change_deg=float(turn),
        max_neighbour_drift_mm=drift,
        unintended_robot_contacts=sorted(unexpected),
        sim_s=float(d.time),
    )


if __name__ == "__main__":
    rows = []
    for ring in [True, False]:
        for deg in [0, 30, 45, 60, 90, 135, 180]:
            rows.append(trial(deg, ring))
            print(json.dumps(rows[-1]), flush=True)
    stress = [trial(30, True, err) for err in (5, 10, 15, 20, 30, 45, 180)]
    Path(__file__).with_name("knight_check.json").write_text(
        json.dumps(
            dict(
                mujoco=mj.__version__,
                description=__doc__,
                trials=rows,
                angle_stress=stress,
            ),
            indent=2,
        )
        + "\n"
    )
