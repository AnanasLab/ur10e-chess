"""Read-only evaluation of three recorded game-six sessions; no access to the arm."""

from pathlib import Path
import argparse, time, json, cv2, chess.pgn, numpy as np, os
from data import P
from recorded_views import calibrated_view
from measure import board
from position import raw, resolve


def clean(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def records():
    game = chess.pgn.read_game((P / "match6/game.pgn").open())
    states = [game.board()] + [m.board() for m in game.mainline()]
    for session, last in [("002213", 10), ("003610", 2), ("004129", 9)]:
        folder = Path(os.environ.get("CHESS_REAL_RUNS", str(P / "runs"))) / (
            "real-20261211-" + session
        )
        for i, p in enumerate(sorted(folder.glob("1*.json"))):
            expected = states[min(last, i)]
            ims = []
            for n, cam in enumerate(["wrist", "shoulder_down", "left", "right"]):
                photo = p.with_name(p.stem + f"-{n}.jpg")
                if not photo.exists():
                    continue
                image = cv2.imread(str(photo))
                ims.append(calibrated_view(cam, image))
            yield session, i, p, expected, ims


def baseline(ims):
    rows = []
    for c, img in ims:
        r, g, b = img.astype("int16").transpose(2, 0, 1)
        m = cv2.morphologyEx(
            ((r > 86) & (r - b > 12) & (g > 52)).astype("uint8"),
            cv2.MORPH_CLOSE,
            np.ones((11, 11), "uint8"),
        )
        rows.append((c, img, [dict(name="board", mask=m, score=1.0)]))
    return board(rows)


def evaluate(out, weights=None, device="cuda"):
    model = None
    if weights:
        from engine import Engine

        model = Engine(
            weights / "A/checkpoint_best_total.pth", weights / "B.pt", device=device
        )
    rows = []
    last = {}
    for session, i, p, b, ims in records():
        r = dict(
            session=session,
            capture=p.stem,
            expected_ply=min(i, {"002213": 10, "003610": 2, "004129": 9}[session]),
            views=len(ims),
        )
        t = time.monotonic()
        try:
            d = model.observe(ims) if model else dict(B=baseline(ims))
            delta = np.linalg.inv(np.array(json.loads(p.read_text())["B"])) @ d["B"]
            r.update(
                mm_vs_archived=float(1000 * np.linalg.norm(delta[:3, 3])),
                deg_vs_archived=float(np.degrees(np.arctan2(delta[1, 0], delta[0, 0]))),
            )
            if model:
                got = {s: o["symbol"] for s, o in d["pieces"].items()}
                ex = {
                    chess.square_name(s): p.symbol() for s, p in b.piece_map().items()
                }
                r.update(
                    wrong=[
                        s for s in sorted(set(got) | set(ex)) if got.get(s) != ex.get(s)
                    ],
                    clock=d.get("clock_error", "readable"),
                    turn_ok=d.get("white_turn") == b.turn,
                )
                decision, reason = resolve(d, last.setdefault(session, chess.Board()))
                if decision is None:
                    r["history_error"] = reason
                else:
                    r["history_wrong"] = [
                        s
                        for s in sorted(set(raw(decision)) | set(ex))
                        if raw(decision).get(s) != ex.get(s)
                    ]
                    last[session] = decision
                r["timings_s"] = d.get("timings_s", {})
        except Exception as e:
            r["error"] = repr(e)
        r["s"] = time.monotonic() - t
        rows.append(r)
        out.write_text(
            json.dumps(
                {
                    "mode": "trained_cascade"
                    if model
                    else "board_geometry_with_color_masks",
                    "reference": "archived estimator for board pose; PGN for position, not independently surveyed ground truth",
                    "rows": rows,
                },
                indent=2,
            )
        )
    if len(rows) != 27:
        raise RuntimeError(
            f"Expected 27 recorded positions, found {len(rows)}; set CHESS_REAL_RUNS to the archive directory"
        )
    print(
        "captures",
        len(rows),
        "errors",
        sum("error" in r for r in rows),
        "exact boards",
        sum(r.get("wrong") == [] for r in rows) if model else "not evaluated",
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("--weights", type=Path)
    a.add_argument("--device", default="cuda")
    v = a.parse_args()
    evaluate(v.out, v.weights, v.device)
