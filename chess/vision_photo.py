"""Generate independent random poses for the photorealistic renderer."""

import json, numpy as np, argparse
from pathlib import Path
from vision import XY


def jobs(root, count):
    L = json.loads(Path(__file__).with_name("layout.json").read_text())
    B, C, T = map(np.array, (L["board"], L["clock"], L["camera"]["T"]))
    pitch = np.array(
        json.loads(Path(__file__).with_name("vision_cal.json").read_text())["pitch"]
    )
    for j in range(count):
        seed = 17290 + j
        r = np.random.default_rng(seed)
        eye = T.copy()
        eye[:3, 3] += r.uniform(-0.002, 0.002, 3)
        pieces = []

        def add(x, y, z):
            a = r.uniform(-np.pi, np.pi)
            c = np.cos(a)
            s = np.sin(a)
            t = B @ np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]])
            pieces.append(
                dict(symbol=str(r.choice(list("PNBRQKpnbrqk"))), T=t.tolist())
            )

        for i in r.permutation(64)[: r.integers(10, 34)]:
            add(*((XY[i] + r.uniform(-0.14, 0.14, 2)) * pitch), 0)
        for i in r.permutation(16)[: r.integers(1, 7)]:
            add(
                0.25 + (i % 2) * 0.061 + r.uniform(-0.007, 0.007),
                (i // 2 - 3.5) * 0.045 + r.uniform(-0.003, 0.003),
                -0.030,
            )
        yield dict(
            T_world_board=B.tolist(),
            T_world_clock=C.tolist(),
            tilt=0 if j % 7 == 6 else 0.07 * (2 * (j % 2) - 1),
            pieces=pieces,
            T_world_cam=eye.tolist(),
            K=L["camera"]["K"],
            size=[1280, 720],
            seed=seed,
            output=str(root / f"{j:05}.jpg"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--count", type=int, default=2000)
    for job in jobs(**vars(p.parse_args())):
        print(json.dumps(job, separators=(",", ":")))
