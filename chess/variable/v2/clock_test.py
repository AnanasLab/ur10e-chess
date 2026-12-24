"""Paired test. No ground-truth transforms enter clock detection."""

from predict import *
from collections import Counter

cv.setNumThreads(3)
root = Path(sys.argv[1])
count = Counter()
errors = []
fail = []
for path in sorted((root / "left").glob("*.json")):
    i = path.stem
    if len(sys.argv) > 2 and int(i) >= int(sys.argv[2]):
        break
    good = 0
    for side in ["left", "right"]:
        folder = root / side
        j = json.loads((folder / path.name).read_text())
        B, C0 = map(np.asarray, (j["T_world_board"], j["T_world_clock"]))
        expected = sides(B, C0, side)
        count[side + "_total"] += 1
        pair = [
            cv.imread(str(folder / f"{i}-{k}.jpg"))[:, :, ::-1].copy()
            for k in ["wrist", "shoulder"]
        ]
        try:
            C, pressed = clock(pair)
        except ValueError as ex:
            count["unread"] += 1
            fail.append([i, side, str(ex)])
            continue
        # The inferred X axis can be reversed if the face is obscured.
        physical = (
            pressed
            if C[:3, 0] @ C0[:3, 0] > 0
            else ("right" if pressed == "left" else "left")
        )

        def point(t, pad):
            return apply(t, [-0.028 if pad == "left" else 0.028, 0.024, 0.048])

        err = (
            np.linalg.norm(
                point(C, sides(B, C, pressed)["robot_pad"])
                - point(C0, expected["robot_pad"])
            )
            * 1000
        )
        errors.append(float(err))
        if physical == side:
            count[side + "_correct"] += 1
            good += 1
        else:
            count["wrong"] += 1
            fail.append([i, side, physical])
    count["both_correct"] += int(good == 2)
print(
    json.dumps(
        dict(
            counts=dict(count),
            failures=fail,
            button_mm_median_p95_max=(
                np.percentile(errors, [50, 95, 100]).tolist() if errors else []
            ),
        ),
        indent=2,
    )
)
