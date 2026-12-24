"""Repeat the same short game with independently displaced and rotated pieces."""

import argparse, json
from pathlib import Path
from types import SimpleNamespace
import chess, game, score, audit, observed


def run(root, seeds):
    rows = []
    for seed in seeds:
        path = root / str(seed)
        args = SimpleNamespace(
            out=path,
            mode="yolo",
            verify=False,
            photo=True,
            seed=seed,
            fen=chess.STARTING_FEN,
            line="selfplay",
            moves="e4 e5 Qh5 Nc6 Bc4 Nf6 *",
            depth=12,
            black_depth=None,
            limit=7,
            weights=None,
        )
        try:
            game.main(args)
            result = score.score(path)
            audit.audit(path)
            observed.measure(path)
            rows.append(
                dict(
                    seed=seed,
                    success=result["terminal"] and result["result"] == "1-0",
                    plies=result["plies"],
                    maximum_mm=result["landing_mm"]["max"],
                )
            )
        except Exception as e:
            rows.append(dict(seed=seed, success=False, error=str(e)))
        (root / "series.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("seeds", type=int, nargs="+")
    a = p.parse_args()
    run(a.root, a.seeds)
