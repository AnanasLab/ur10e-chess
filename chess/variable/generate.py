"""Board-relative clock poses and two calibrated pinhole RGB views."""

import json, sys, math
from pathlib import Path
import numpy as np, cv2 as cv, chess
from scipy.spatial.transform import Rotation
from v2.bounds import collision, data as environment, sample_clock

root = Path(__file__).resolve().parents[1]
cams = json.loads((root / "live/cameras.json").read_text())
L = json.loads((root / "layout.json").read_text())
rest = json.loads((root / "photo_hand.json").read_text())
hand = {k: (np.array(cams["wrist"]["T"]) @ m).tolist() for k, m in rest.items()}
plane = np.array(L["board"])
plane[:3, 3] = L["table"]


def pose(x, y, z, a):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("z", a).as_matrix()
    t[:3, 3] = x, y, z
    return t


table = np.asarray(next(iter(environment["tables"].values())))


def scene(i):
    r = np.random.default_rng(540000 + i)
    u = r.uniform

    def sample(z):
        return plane @ pose(*u(table.min(0), table.max(0)), z, u(-np.pi, np.pi))

    while True:
        B = sample(0.03)
        C = sample_clock(B, r)
        if collision(B, C) is None:
            break
    board = chess.Board()
    for _ in range(int(r.integers(0, 95))):
        if board.is_game_over():
            break
        moves = list(board.legal_moves)
        caps = [m for m in moves if board.is_capture(m)]
        board.push(r.choice(caps if caps and r.random() < 0.30 else moves))
    pieces = []
    for sq, p in board.piece_map().items():
        x, y = (np.array([sq % 8, sq // 8]) - 3.5) * [0.04423, 0.04454] + u(
            -0.004, 0.004, 2
        )
        yaw = u(-np.pi, np.pi)
        pieces.append(
            dict(
                symbol=p.symbol(),
                square=chess.square_name(sq),
                xy=[x, y],
                yaw=yaw,
                T=(B @ pose(x, y, 0, yaw)).tolist(),
            )
        )
    return dict(
        T_world_board=B.tolist(),
        T_world_clock=C.tolist(),
        tilt=float(r.choice([-1, 1]) * 0.0751),
        pieces=pieces,
        seed=540000 + i,
        hand=hand,
        fen=board.fen(),
    )


if __name__ == "__main__":
    for i in range(int(sys.argv[1])):
        j = scene(i)
        Path("frames").mkdir(exist_ok=True)
        Path(f"frames/{i:05}.json").write_text(json.dumps(j))
        for tag in (
            ["wrist", "shoulder_down"] if i % 10 == 0 or i % 10 == 1 else ["wrist"]
        ):
            c = cams[tag]
            print(
                json.dumps(
                    dict(
                        j,
                        T_world_cam=c["T"],
                        T_world_wrist=cams["wrist"]["T"],
                        K=c["K"],
                        size=c["size"],
                        output=f"frames/{i:05}-{tag}.jpg",
                    )
                )
            )
