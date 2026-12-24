"""Measure the settled board and table at each handover using the saved trace."""

import json, sys
from pathlib import Path
import numpy as np
from scene import B, C, a, build, xy
from table import rect_dist
from score import dist
import chess


def measure(path):
    d = json.loads((path / "run.json").read_text())
    trace = np.load(path / "trace.npz")
    q = trace["q"]
    m, _, _, pieces = build(d["seed"], d["fen"])
    adr = {k: m.jnt_qposadr[m.body_jntadr[m.body(k).id]] for k in pieces}
    board = chess.Board(d["fen"])
    errors = []
    gaps = []
    rows = []
    for i, move in enumerate(d["moves"]):
        turn = board.parse_uci(move["uci"])
        dst = [chess.square_name(turn.to_square)]
        if board.is_castling(turn):
            dst.append(("g" in dst[0] and "f" or "d") + dst[0][1])
        board.push(turn)
        frame = q[
            min(
                len(q) - 1,
                round((move["start"] + move["cycle_s"]) / float(trace["dt"])) - 1,
            )
        ]
        parked = []
        for name, k in pieces.items():
            pos = frame[adr[name] : adr[name] + 3]
            p = B[:3, :3].T @ (pos - B[:3, 3])
            if p[2] < -0.015:
                parked.append((name, pos, p[:2], a.BASE[k.lower()] / 2))
        for tr in move["transfers"]:
            name = tr["body"]
            pos = frame[adr[name] : adr[name] + 3]
            p = B[:3, :3].T @ (pos - B[:3, 3])
            if p[2] < -0.015:
                radius = a.BASE[pieces[name].lower()] / 2
                g = (
                    min(
                        [
                            rect_dist(p[:2], [0.21625, 0.210]),
                            rect_dist(
                                (C[:3, :3].T @ (pos - C[:3, 3]))[:2],
                                a.CLOCK_SIZE[:2] / 2,
                            ),
                        ]
                        + [
                            np.linalg.norm(p[:2] - v) - r
                            for n, _, v, r in parked
                            if n != name
                        ]
                    )
                    - radius
                )
                gaps.append(1000 * g)
                rows.append(dict(ply=i + 1, body=name, gap_mm=g * 1000))
            else:
                square = dst.pop(0)
                err = 1000 * np.linalg.norm(p[:2] - xy(square))
                errors.append(err)
                rows.append(dict(ply=i + 1, body=name, square=square, error_mm=err))
        assert not dst
    summary = dict(
        settled_board_mm=dist(errors),
        parked_edge_gap_mm=dist(gaps),
        render_wall_s=dist([o["render_s"] for o in d["observations"]]),
    )
    print(path, summary)
    (path / "placement.json").write_text(
        json.dumps(dict(summary=summary, rows=rows), indent=2)
    )


if __name__ == "__main__":
    for path in sys.argv[1:]:
        measure(Path(path))
