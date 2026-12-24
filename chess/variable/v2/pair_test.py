from predict import *
from collections import Counter

cv.setNumThreads(3)
folder = Path(sys.argv[1])
model = cv.dnn.readNetFromONNX(sys.argv[2])
stats = Counter()
errors = []
for path in sorted(folder.glob("*.json")):
    if int(path.stem) % 10:
        continue
    j = json.loads(path.read_text())
    stats["frames"] += 1
    B0, C0 = map(np.asarray, (j["T_world_board"], j["T_world_clock"]))
    true = sides(B0, C0, "right" if j["tilt"] > 0 else "left")
    stats["white" if true["robot_white"] else "black"] += 1
    pair = [
        cv.imread(str(folder / (path.stem + "-" + k + ".jpg")))[:, :, ::-1].copy()
        for k in ["wrist", "shoulder"]
    ]
    try:
        _, B = localize(pair[0])
    except ValueError:
        continue
    pred = decode(logits(pair[0], B, model))
    exact = {s: o["symbol"] for s, o in pred.items()} == {
        o["square"]: o["symbol"] for o in j["pieces"]
    }
    stats["position"] += int(exact)
    try:
        C, pressed = clock(pair)
    except ValueError:
        continue
    side = sides(B, C, pressed)

    def button(T, d):
        return apply(T, [-0.028 if d["robot_pad"] == "left" else 0.028, 0.024, 0.048])

    err = float(np.linalg.norm(button(C, side) - button(C0, true)) * 1000)
    errors.append(err)
    correct = (
        side["our_turn"] == true["our_turn"]
        and side["robot_white"] == true["robot_white"]
    )
    stats["clock_read"] += 1
    stats["color_and_turn"] += int(correct)
    stats["position_color_turn_button_within_5mm"] += int(
        exact and correct and err <= 5
    )
print(
    json.dumps(
        dict(
            counts=dict(stats),
            button_mm_median_p95_max=(
                np.percentile(errors, [50, 95, 100]).tolist() if errors else []
            ),
        ),
        indent=2,
    )
)
