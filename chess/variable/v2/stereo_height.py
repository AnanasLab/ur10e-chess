"""Triangulate hand-marked top centres in undistorted archive images."""

from pathlib import Path
import sys, itertools

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import *
from scipy.optimize import least_squares

f = ROOT / "runs/real-20261210-175657/1796914625485946000.json"
B = np.array(json.loads(f.read_text())["B"])
marks = {
    "e8": [[772.625, 160.375], [1057.875, 581.375]],
    "e1": [[729.375, 459.625], [1005.375, 874.375]],
    "d8": [[728.625, 159.125], [1003.625, 591.625]],
    "d1": [[684.625, 449.875], [933.375, 876.875]],
}
result = {}
for sq, obs in marks.items():

    def fit(delta):
        def error(p):
            return (
                np.concatenate(
                    [
                        project(cams[k], apply(B, [p * 0.001]))[0] - v
                        for k, v in zip(["wrist", "shoulder_down"], obs)
                    ]
                )
                - delta
            )

        return least_squares(error, [0, 0, 85])

    r = fit(0)
    h = [fit(delta).x[2] for delta in itertools.product([-1.5, 1.5], repeat=4)]
    result[sq] = dict(
        uv=obs,
        xyz_mm=r.x.tolist(),
        residual_px=r.fun.tolist(),
        height_range_mark_perturbation_mm=[min(h), max(h)],
    )
print(json.dumps(result, indent=2))
