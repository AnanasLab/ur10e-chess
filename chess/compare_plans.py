"""Score an already finished image-only reconstruction against the execution log."""

import argparse, json
from pathlib import Path
import chess
import numpy as np
from score import dist


def compare(folder):
    log = json.loads((folder / "run.json").read_text())
    replay = json.loads((folder / "from-images.json").read_text())
    b = chess.Board()
    count = 0
    elapsed = []
    for i, (real, plan) in enumerate(zip(log["moves"], replay["moves"], strict=True)):
        obs = log["observations"][i]
        assert plan["pressed"] == obs["pressed"]
        assert plan["uci"] == real["uci"]
        b.push_uci(plan["uci"])
        elapsed.append(real["cycle_s"] + plan["decision_s"])
        for a, p in zip(real["transfers"], plan["transfers"], strict=True):
            assert a["source"] == p["source"]
            o = obs["pieces"][a["source"]]
            assert np.allclose([o["x"], o["y"]], p["center"], atol=1e-7, rtol=0)
            assert np.allclose(a["destination"], p["destination"], atol=1e-7, rtol=0)
            assert abs(a["lift_mm"] - p["lift_mm"]) < 1e-4
            count += 1
    assert b.is_checkmate() and b.fen() == replay["terminal_fen"]
    assert b.result() == replay["result"] == log["result"]
    assert replay["duplicates_ignored"] == len(log["moves"])
    summary = dict(
        plies=len(log["moves"]),
        matching_transfers=count,
        ignored_duplicates=replay["duplicates_ignored"],
        result=b.result(),
        decision_wall_s=dist([r["decision_s"] for r in replay["moves"]]),
        estimated_cycle_with_decision_s=dist(elapsed),
    )
    (folder / "comparison.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Compare the standard self-play demo (no promotions) with image_game output."
    )
    p.add_argument("folder", type=Path)
    compare(p.parse_args().folder)
