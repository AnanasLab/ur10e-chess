from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scene import *
import chess.pgn, table, players

D = Path(__file__).resolve().parent
W = ROOT.parents[1] / "work/g11"
cams = json.loads((ROOT / "live/cameras.json").read_text())
game = chess.pgn.read_game((D / "game.pgn").open())
moves = list(game.mainline_moves())
assert not game.errors and len(moves) == 136


def dump(x):
    return json.dumps(x, default=lambda v: v.tolist(), ensure_ascii=False)


def poses(pieces):
    return [
        dict(
            symbol=o["symbol"],
            T=B @ local(o["x"], o["y"], o.get("z", 0), o.get("yaw", 0)),
        )
        for o in pieces
    ]


def jobs(tag, items, tilt):
    for k in ["wrist", "shoulder_down"]:
        c = cams[k]
        yield dict(
            output=f"g11/{tag}-{k}.jpg",
            K=c["K"],
            size=c["size"],
            T_world_cam=c["T"],
            T_world_wrist=cams["wrist"]["T"],
            T_world_board=B,
            T_world_clock=C,
            tilt=tilt,
            pieces=items,
        )


def initial():
    return {
        s: dict(
            symbol=k, x=xy(s)[0], y=xy(s)[1], yaw=(1 if k.isupper() else -1) * np.pi / 2
        )
        for s, k in players.expected(chess.Board()).items()
    }


def references():
    b = chess.Board()
    pieces = initial()
    stock = []
    for i, move in enumerate(moves + [None]):
        yield b.copy(), dict(pieces=pieces.copy(), stock=stock.copy(), B=B, C=C)
        if move is None:
            break
        for seen, s, dst, z in players.tasks(
            b, move, dict(pieces=pieces, stock=stock), B, C
        ):
            o = dict(seen[s], x=dst[0], y=dst[1], z=z)
            pieces.pop(s)
            if z < 0:
                stock.append(o)
            else:
                pieces[
                    min(chess.SQUARE_NAMES, key=lambda sq: np.linalg.norm(xy(sq) - dst))
                ] = o
        b.push(move)
        assert players.expected(b) == {s: o["symbol"] for s, o in pieces.items()}


if __name__ == "__main__":
    for i, (b, d) in enumerate(references()):
        for j in jobs(
            f"ref{i:02}",
            poses(list(d["pieces"].values()) + d["stock"]),
            0.0751 if b.turn else -0.0751,
        ):
            print(dump(j))
