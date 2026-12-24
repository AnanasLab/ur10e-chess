"""Serial RGB promotion cases. Exercise capture, recovery of the same body, and refusal."""

import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import chess

HERE = Path(__file__).resolve().parent


def run(case, folder, weights, square="a", seed=0, photo=False, refine_stock=False):
    piece = "Q" if case == "missing" else case.upper()
    target = "N" if case == "missing" else piece
    pawn = "P6k" if square == "a" else f"{ord(square) - 97}P{6 - (ord(square) - 97)}k"
    fen = f"3r4/{pawn}/8/8/3{piece}4/8/8/7K b - - 0 1"
    b = chess.Board(fen)
    assert b.is_valid()
    moves = f"Rxd4 {square}8={target}"
    for san in moves.split():
        b.push_san(san)
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "game.py",
        "--mode",
        "yolo",
        "--weights",
        str(weights),
        "--verify",
        "--line",
        "mate",
        "--limit",
        "2",
        "--seed",
        str(seed),
        "--fen",
        fen,
        "--moves",
        moves,
        "--out",
        str(folder),
    ]
    if photo:
        cmd.append("--photo")
    if refine_stock:
        cmd.append("--refine-stock")
    print(case, fen, moves, flush=True)
    with (folder / "log.txt").open("w") as log:
        proc = subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    if not (folder / "run.json").exists():
        return dict(ok=False, error=(folder / "log.txt").read_text()[-1000:])
    r = json.loads((folder / "run.json").read_text())
    row = dict(
        ok=False,
        fen=fen,
        moves=moves,
        seed=seed,
        weights=r["weights"],
        sim_s=r["sim_s"],
    )
    if proc.returncode or "error" in r:
        row["error"] = r.get("error", (folder / "log.txt").read_text()[-1000:])
        return row
    try:
        assert r["mode"] == "yolo" and r["verify"] and r["photo"] == photo
        assert all(
            r["weights"][f.name] == hashlib.sha256(f.read_bytes()).hexdigest()
            for f in weights.glob("vision_*.onnx")
        )
        obs = r["observations"]
        moves = r["moves"]
        assert (
            len(obs) == 1 + len(moves)
            and [o["pressed"] for o in obs] == ["left", "right", "left"][: len(obs)]
        )
        assert [o["symbol"] for o in obs[1]["stock"]] == [piece]
        assert moves[0]["uci"] == "d8d4"
        captured = moves[0]["transfers"][0]["body"]
        assert captured == "man_d4"
        if case == "missing":
            assert len(moves) == 1 and r["skipped_move"] == square + "7" + square + "8n"
            assert len(moves[0]["transfers"]) == 2
            assert abs(r["sim_s"] - (moves[0]["start"] + moves[0]["cycle_s"])) < 1e-8
            row.update(skipped=r["skipped"], extra_motion_s=0)
        else:
            assert len(moves) == 2 and len(moves[1]["transfers"]) == 2
            assert moves[1]["transfers"][1]["body"] == captured
            assert moves[1]["transfers"][0]["body"] == "man_" + square + "7"
            assert obs[-1]["pieces"][square + "8"]["symbol"] == target
            assert [o["symbol"] for o in obs[-1]["stock"]] == ["P"]
            row.update(reused_body=captured, promotion_s=moves[1]["cycle_s"])
        transfers = [t for m in moves for t in m["transfers"]]
        assert all(t["both_pads"] and not t["unexpected"] for t in transfers)
        row.update(
            ok=True,
            transfers=len(transfers),
            max_landing_mm=max(t["landing_mm"] for t in transfers),
        )
    except (AssertionError, KeyError, IndexError) as e:
        import traceback

        row.update(error=traceback.format_exc())
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cases", nargs="*", default=["q", "r", "b", "n", "missing"])
    p.add_argument("--out", type=Path, default=HERE / "evidence/special")
    p.add_argument("--weights", type=Path, default=HERE / "evidence/v3")
    p.add_argument("--square", default="a")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--photo", action="store_true")
    p.add_argument("--refine-stock", action="store_true")
    args = p.parse_args()
    if not __debug__:
        p.error("Run verification without Python -O.")
    failures = []
    for case in args.cases:
        if case not in ("q", "r", "b", "n", "missing"):
            p.error("Choose q, r, b, n or missing.")
        folder = args.out.resolve() / case
        row = run(
            case,
            folder,
            args.weights.resolve(),
            args.square,
            args.seed,
            args.photo,
            args.refine_stock,
        )
        (folder / "check.json").write_text(json.dumps(row, indent=2))
        print(row, flush=True)
        if not row["ok"]:
            failures.append(case)
    if failures:
        raise SystemExit("Failed cases: " + ", ".join(failures))
