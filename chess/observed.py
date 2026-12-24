"""Offline cross-checks against recorded free-body states at each camera exposure."""

import json, sys
from pathlib import Path
import numpy as np, chess
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from scene import B, build, world
from players import expected, symbols
from score import dist


def measure(path):
    d = json.loads((path / "run.json").read_text())
    tr = np.load(path / "trace.npz")
    m, _, _, pieces = build(d["seed"], d["fen"])
    b = chess.Board(d["fen"])
    adr = [m.jnt_qposadr[m.body_jntadr[m.body(n).id]] for n in pieces]
    raw = neural = final = total = located = classified = reported = stock_exact = 0
    errors = []
    off = []
    yaw = []
    bad = []
    for i, obs in enumerate(d["observations"]):
        q = (
            tr["q"][
                min(
                    len(tr["q"]) - 1,
                    round(d["moves"][i]["start"] / float(tr["dt"])) - 1,
                )
            ]
            if i < len(d["moves"])
            else tr["q"][-1]
        )
        known = expected(b)
        seen = symbols(obs["pieces"])
        network = obs.get("raw", seen)
        raw += obs.get("yolo_labels", network) == known
        neural += network == known
        final += seen == known
        T = np.array(obs["board_pose"])
        table = []
        for j, k in zip(adr, pieces.values()):
            xyz = B[:3, :3].T @ (q[j : j + 3] - B[:3, 3])
            if xyz[2] < -0.015:
                table.append((k, q[j : j + 3]))
                continue
            from scene import a

            f, r = np.rint(xyz[:2] / a.PITCH + 3.5).astype(int)
            s = chess.square_name(8 * r + f)
            det = obs["pieces"][s]
            assert det["symbol"] == k
            errors.append(
                1000 * np.linalg.norm(world(T, [det["x"], det["y"], 0]) - q[j : j + 3])
            )
            if k.lower() == "n":
                heading = (
                    T[:3, :3].T
                    @ Rotation.from_quat(np.roll(q[j + 3 : j + 7], -1)).as_matrix()[
                        :, 0
                    ]
                )
                yaw.append(
                    abs(
                        np.degrees(
                            np.angle(
                                np.exp(
                                    1j
                                    * (det["yaw"] - np.arctan2(heading[1], heading[0]))
                                )
                            )
                        )
                    )
                )
        found = obs["stock"]
        total += len(table)
        reported += len(found)
        right = 0
        if table and found:
            cost = np.array(
                [
                    [
                        np.linalg.norm(world(T, [o["x"], o["y"], o["z"]]) - p)
                        for o in found
                    ]
                    for k, p in table
                ]
            )
            for u, v in zip(*linear_sum_assignment(cost)):
                if cost[u, v] > 0.015:
                    continue
                located += 1
                off.append(1000 * cost[u, v])
                right += int(table[u][0] == found[v]["symbol"])
        classified += right
        stock_exact += right == len(found) == len(table)
        if right != len(table) or len(found) != len(table):
            bad.append(
                dict(ply=i, expected=len(table), reported=len(found), correct=right)
            )
        if i < len(d["moves"]):
            b.push_uci(d["moves"][i]["uci"])
    out = dict(
        frames=len(d["observations"]),
        raw_yolo_exact=raw,
        neural_exact=neural,
        final_exact=final,
        board_center_mm=dist(errors),
        knight_directed_deg=dist(yaw),
        table_instances=total,
        table_reported=reported,
        table_located_within_15mm=located,
        table_class_and_location_correct=classified,
        table_exact_frames=stock_exact,
        table_error_mm=dist(off),
        table_failures=bad,
    )
    (path / "observed.json").write_text(json.dumps(out, indent=2))
    print(path, {k: v for k, v in out.items() if isinstance(v, int)}, flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        measure(Path(p))
