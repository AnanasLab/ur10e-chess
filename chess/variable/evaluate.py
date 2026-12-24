"""Truth is read only after inference. Count unavailable results as misses."""

from detect import *
from collections import Counter


def inspect(pair):
    result = {}
    try:
        _, B = board(pair[0])
        result.update(B=B, pieces=pieces(pair[0], B))
    except ValueError:
        pass
    try:
        C, p = clock(pair)
        result.update(C=C, pressed=p)
    except ValueError:
        pass
    return result


def run(folder, limit, split):
    stats = Counter()
    errors = {k: [] for k in ("board_mm", "pad_mm", "piece_mm", "knight_deg")}
    for i in range(split, limit, 10):
        f = folder / f"{i:05}"
        pair = [
            cv.imread(str(f) + "-" + k + ".jpg") for k in ("wrist", "shoulder_down")
        ]
        if any(im is None for im in pair):
            raise FileNotFoundError(f)
        d = inspect([im[:, :, ::-1].copy() for im in pair])
        j = json.loads(f.with_suffix(".json").read_text())
        B, C = map(np.array, [j["T_world_board"], j["T_world_clock"]])
        expected = sides(B, C, "right" if j["tilt"] > 0 else "left")
        stats["frames"] += 1
        stats["white" if expected["robot_white"] else "black"] += 1
        truth = {p["square"]: p for p in j["pieces"]}
        exact = turn = color = pad = False
        if "B" in d:
            stats["boards"] += 1
            errors["board_mm"].append(np.linalg.norm(d["B"][:3, 3] - B[:3, 3]) * 1000)
            color = sides(d["B"], C, "right")["robot_white"] == expected["robot_white"]
            stats["color_correct"] += int(color)
            stats["orientation_correct"] += int(B[:3, 0] @ d["B"][:3, 0] > 0.999)
            hits = 0
            for sq in NAMES:
                a = truth.get(sq, {})
                b = d["pieces"].get(sq, {})
                if a.get("symbol") != b.get("symbol"):
                    continue
                hits += 1
                if not a:
                    continue
                errors["piece_mm"].append(
                    1000
                    * np.linalg.norm(
                        apply(B, [*a["xy"], 0]) - apply(d["B"], [b["x"], b["y"], 0])
                    )
                )
                if a["symbol"].lower() == "n":
                    errors["knight_deg"].append(
                        abs(np.rad2deg(np.angle(np.exp(1j * (a["yaw"] - b["yaw"])))))
                    )
            stats["squares_correct"] += hits
            exact = hits == 64
            stats["exact"] += int(exact)
        if "C" in d:
            stats["clocks"] += 1
            s = sides(B, d["C"], d["pressed"])
            turn = s["our_turn"] == expected["our_turn"]
            stats["turn_correct"] += int(turn)

            def point(t, p):
                return apply(t, [-0.028 if p == "left" else 0.028, 0.024, 0.048])

            err = 1000 * np.linalg.norm(
                point(C, expected["robot_pad"]) - point(d["C"], s["robot_pad"])
            )
            errors["pad_mm"].append(err)
            pad = err < 5
            stats["pad_within_5mm"] += int(pad)
        stats["joint_correct"] += int(exact and color and turn and pad)
    return dict(
        counts=dict(stats),
        errors={
            k: dict(n=len(v), median_p95_max=np.percentile(v, [50, 95, 100]).tolist())
            for k, v in errors.items()
            if v
        },
    )


if __name__ == "__main__":
    print(
        json.dumps(run(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])), indent=2)
    )
