"""Recount cached outputs from bench.py without using any expected moves in inference."""

from predict import *
import chess
from collections import Counter


def summarize(folder, model, lo, hi):
    result = Counter()
    errors = Counter()
    positions = set()
    for i, fen in enumerate(json.loads((HERE / "archive.json").read_text()).values()):
        if not lo <= i < hi:
            continue
        positions.add(fen)
        truth = {
            chess.square_name(s): p.symbol()
            for s, p in chess.Board(fen).piece_map().items()
        }
        z = np.load(folder / f"{model}-{i}.npy")
        raw = {s: SYMS[k] for s, k in zip(NAMES, z[:, :13].argmax(1))}
        kit = {s: o["symbol"] for s, o in decode(z).items()}
        result["frames"] += 1
        for method, p in [("raw", raw), ("kit", kit)]:
            wrong = [
                s + truth.get(s, ".") + ">" + p.get(s, ".")
                for s in NAMES
                if truth.get(s, ".") != p.get(s, ".")
            ]
            result[method + "_exact"] += int(not wrong)
            result[method + "_squares"] += 64 - len(wrong)
            if method == "kit":
                errors.update(wrong)
    return dict(result, distinct=len(positions), errors=dict(errors))


if __name__ == "__main__":
    print(
        json.dumps(
            {
                m: {
                    k: summarize(Path(sys.argv[1]), m, a, b)
                    for k, a, b in [("dev", 0, 21), ("later", 21, 34), ("all", 0, 34)]
                }
                for m in sys.argv[2:]
            },
            indent=2,
        )
    )
