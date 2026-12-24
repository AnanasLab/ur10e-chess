"""Recompute game metrics from the saved evidence, without running a policy."""

from pathlib import Path
import json, sys, numpy as np, chess
from players import expected, symbols, diff


def dist(values):
    if not len(values):
        return None
    a = np.asarray(values, float)
    return dict(
        n=len(a),
        mean=a.mean(),
        median=np.median(a),
        p95=np.percentile(a, 95),
        max=a.max(),
        min=a.min(),
    )


def score(path):
    d = json.loads((path / "run.json").read_text())
    obs = d["observations"]
    moves = d["moves"]
    b = chess.Board(d["fen"])
    raw = exact = clocks = tp = gt = pred = 0
    bad = []
    captures = castles = promotions = 0
    assert not d.get("error"), d.get("error")
    assert len(obs) == len(moves) + 1
    for i, o in enumerate(obs):
        known = expected(b)
        seen = symbols(o["pieces"])
        network = o.get("raw", seen)
        exact += seen == known
        raw += network == known
        if network != known:
            bad.append([i, diff(network, known)])
        tp += sum(known.get(k) == v for k, v in network.items())
        gt += len(known)
        pred += len(network)
        clocks += o["pressed"] == ("right" if b.turn else "left")
        if i < len(moves):
            m = b.parse_uci(moves[i]["uci"])
            captures += b.is_capture(m)
            castles += b.is_castling(m)
            promotions += bool(m.promotion)
            b.push(m)
    tr = [v for row in moves for v in row["transfers"]]
    assert len(tr) == len(moves) + captures + castles + promotions
    assert all(t["both_pads"] and not t["unexpected"] for t in tr)
    assert exact == clocks == len(obs)
    presses = [e for e in d["events"] if e["phase"] == "press"]
    assert len(presses) == len(moves) and all(
        any(v == "clock_button" for u, v in e["contacts"]) for e in presses
    )
    trace = np.load(path / "trace.npz")
    assert abs(len(trace["q"]) * float(trace["dt"]) - d["sim_s"]) < 0.021
    assert b.result() == d.get("result", b.result())
    result = dict(
        mode=d["mode"],
        photo=d.get("photo"),
        verification=d.get("verify"),
        result=b.result(),
        terminal=b.is_game_over(),
        plies=len(moves),
        engine_plies=sum(m["source"] == "Stockfish" for m in moves),
        captures=captures,
        castles=castles,
        promotions=promotions,
        transfers=len(tr),
        frames=len(obs),
        exact=exact,
        raw_exact=raw,
        raw_F1=2 * tp / (gt + pred),
        clock_correct=clocks,
        presses=len(presses),
        simulation_s=d["sim_s"],
        cycle_s=dist([m["cycle_s"] for m in moves]),
        single_cycle_s=dist([m["cycle_s"] for m in moves if len(m["transfers"]) == 1]),
        double_cycle_s=dist([m["cycle_s"] for m in moves if len(m["transfers"]) == 2]),
        through_press_s=dist([e["end"] - m["start"] for e, m in zip(presses, moves)]),
        vision_wall_s=dist([o["seconds"] for o in obs]),
        engine_wall_s=dist([m["think_s"] for m in moves if m["source"] == "Stockfish"]),
        center_mm=dist([v for o in obs for v in o["center_mm"].values()]),
        raw_errors=bad,
    )
    for key in ["landing_mm", "other_drift_mm", "pre_release_mm", "peak_mm"]:
        result[key] = dist([t[key] for t in tr])
    (path / "metrics.json").write_text(json.dumps(result, indent=2))
    print(
        path,
        b.result(),
        len(moves),
        len(tr),
        raw,
        exact,
        clocks,
        result["landing_mm"],
        flush=True,
    )
    return result


if __name__ == "__main__":
    for path in sys.argv[1:]:
        score(Path(path))
