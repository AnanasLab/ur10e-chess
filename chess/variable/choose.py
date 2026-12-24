"""Offline only. Print the move and physical button target from a calibrated image pair."""

from detect import *
import argparse, shutil, chess.engine
from real_view import position


def choose(pair, rounded=False):
    perception = None
    if rounded:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "v2"))
        from predict import position as perception
    d = observe(pair, perception=perception)
    b = position(d)
    move = None
    if d["our_turn"] and not b.is_game_over():
        with chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish")) as engine:
            move = engine.play(b, chess.engine.Limit(depth=12)).move.uci()
    return dict(
        board=b.board_fen(),
        robot="white" if d["robot_white"] else "black",
        turn="white" if b.turn else "black",
        move=move,
        button=d["robot_pad"],
        target_m=d["point"].tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wrist")
    p.add_argument("shoulder")
    p.add_argument("--real", action="store_true")
    p.add_argument(
        "--rounded",
        action="store_true",
        help="Use the video-fitted pieces network and metric board locator",
    )
    args = p.parse_args()
    pair = [cv.imread(f)[:, :, ::-1].copy() for f in (args.wrist, args.shoulder)]
    if args.real:
        pair = [pinhole(im, cams[k]) for im, k in zip(pair, ("wrist", "shoulder_down"))]
    print(json.dumps(choose(pair, args.rounded), indent=2))
