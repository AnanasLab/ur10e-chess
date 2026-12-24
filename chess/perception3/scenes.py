"""Independent, resumable LightFit training scenes. All lengths are in metres."""

from pathlib import Path
import argparse, json, sys, gzip
import numpy as np
from scipy.spatial.transform import Rotation
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "variable/v2"))
import bounds as g

cams = json.loads((ROOT / "live/cameras.json").read_text())


def pose(x=0, y=0, z=0, a=0):
    t = np.eye(4)
    t[:3, 3] = x, y, z
    t[:3, :3] = Rotation.from_euler("z", a).as_matrix()
    return t


def aligned(B):
    cam = cams["wrist"]
    K = np.array(cam["K"])
    w, h = cam["size"]
    axes = [pose(a=q * np.pi / 2) @ np.diag([1, -1, -1, 1]) for q in range(4)]
    a = min(
        axes,
        key=lambda a: Rotation.from_matrix(
            np.array(cam["T"])[:3, :3].T @ B[:3, :3] @ a[:3, :3]
        ).magnitude(),
    )
    z = max(
        0.505,
        max(
            K[0, 0] * 0.433 / (w - 60),
            K[1, 1] * max(0.4325 if abs(a[1, 0]) > 0.5 else 0.420, 0.420) / (552 - 60),
        ),
    )
    return (
        B
        @ a
        @ pose(
            (K[0, 2] - (w - 1) / 2) * z / K[0, 0], (K[1, 2] - 275.5) * z / K[1, 1], -z
        )
    )


def sample(i, out, seed=181200):
    import chess
    r = np.random.default_rng(seed + i)
    for _ in range(5000):
        B = g.plane @ pose(
            r.uniform(-0.33, 0.24),
            r.uniform(-0.071, 0.035),
            0.03,
            r.uniform(-np.pi, np.pi),
        )
        C = g.sample_clock(B, r)
        if not g.collision(B, C):
            break
    else:
        raise RuntimeError("board placement")
    b = chess.Board()
    for _ in range(int(r.integers(0, 112))):
        moves = list(b.legal_moves)
        if not moves:
            break
        weights = np.array([3 if b.is_capture(m) else 1 for m in moves], float)
        b.push(moves[r.choice(len(moves), p=weights / weights.sum())])
    pieces = []

    def add(symbol, sq, t):
        pieces.append(dict(symbol=symbol, square=sq, T=t.tolist()))

    for sq, p in sorted(b.piece_map().items()):
        xy = (np.array([sq % 8, sq // 8]) - 3.5) * [0.04423, 0.04454] + r.uniform(
            -0.004, 0.004, 2
        )
        add(
            p.symbol(),
            chess.square_name(sq),
            B @ pose(*xy, 0, r.uniform(-np.pi, np.pi)),
        )
    other = Counter(p.symbol() for p in chess.Board().piece_map().values()) - Counter(
        p["symbol"] for p in pieces
    )

    def free(t, rad):
        # Project each footprint against the actual table and solid walls.
        rect = g.rect(t, rad, rad)
        return (
            not g.collision(B, t)
            and not g.overlaps(rect, g.rect(C, 0.070, 0.0465))
            and not g.overlaps(rect, g.rect(B, 0.21625, 0.21))
            and all(
                np.linalg.norm(t[:3, 3] - np.array(p["T"])[:3, 3]) > rad + 0.022
                for p in pieces
            )
        )

    for k in list(other.elements())[:8]:
        for _ in range(60):
            t = B @ pose(
                r.choice([-1, 1]) * r.uniform(0.246, 0.56),
                r.uniform(-0.24, 0.24),
                -0.03,
                r.uniform(-np.pi, np.pi),
            )
            if free(t, 0.022):
                add(k, None, t)
                break
    obstacle = None
    for _ in range(60):
        t = B @ pose(
            r.choice([-1, 1]) * r.uniform(0.268, 0.56),
            r.uniform(-0.22, 0.22),
            -0.03,
            r.uniform(-np.pi, np.pi),
        )
        if free(t, 0.042):
            obstacle = t.tolist()
            break
    tilt = float(r.choice([-0.0751, 0.0751, 0.0], p=[0.47, 0.47, 0.06]))
    A = aligned(B)
    home = np.array(cams["wrist"]["T"])
    knights = [p for p in pieces if p["symbol"].lower() == "n" and p["square"]]
    focus = knights[int(r.integers(len(knights)))] if knights else pieces[0]
    # Optical distance follows the wrist-to-fingertip offset at pregrasp.
    close = (
        B
        @ pose(
            *(np.linalg.inv(B) @ np.array(focus["T"]))[:2, 3],
            0,
            r.uniform(-np.pi, np.pi),
        )
        @ pose(-0.013, 0.075, r.uniform(0.354, 0.393))
        @ np.diag([1, -1, -1, 1])
    )
    for view, cam, T in [
        ("search", "wrist", home),
        ("aligned", "wrist", A),
        ("shoulder_down", "shoulder_down", None),
        ("left", "left", None),
        ("right", "right", None),
        ("close", "wrist", close),
    ]:
        c = cams[cam]
        T = np.array(c["T"]) if T is None else T
        j = dict(
            scene=i,
            arm_render="calibrated_link_poses",
            view=view,
            camera=cam,
            seed=seed + i,
            size=c["size"],
            K=c["K"],
            T_world_cam=T.tolist(),
            T_world_wrist=(T if cam == "wrist" else home).tolist(),
            T_world_board=B.tolist(),
            T_world_clock=C.tolist(),
            tilt=tilt,
            fen=b.fen(),
            target=focus["square"],
            pieces=pieces,
            focus=float(max(0.1, (np.linalg.inv(T) @ B)[2, 3] - 0.04)),
            output=str(out / "frames" / f"{i:05}-{view}.png"),
        )
        if obstacle is not None:
            j["obstacle"] = obstacle
        yield j


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--start", type=int, default=0)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for i in range(a.start, a.start + a.count):
        with gzip.open(out / f"{i:05}.jsonl.gz", "wt") as f:
            for j in sample(i, out):
                print(json.dumps(j, separators=(",", ":")), file=f)
