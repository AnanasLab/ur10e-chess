"""Audit every scene and evaluate the excluded 10% using pixels only."""

from predict import *
from bounds import collision
from collections import Counter

cv.setNumThreads(3)


def run(folder, weights):
    stats = Counter()
    dist = []
    yaw = []
    model = cv.dnn.readNetFromONNX(str(weights))
    for path in sorted(folder.glob("*.json")):
        i = int(path.stem)
        j = json.loads(path.read_text())
        reason = collision(np.array(j["T_world_board"]), np.array(j["T_world_clock"]))
        if reason:
            raise ValueError((path, reason))
        image = folder / f"{i:05}-wrist.jpg"
        if not image.exists():
            raise FileNotFoundError(image)
        stats["checked"] += 1
        if i % 10:
            continue
        stats["test"] += 1
        im = cv.imread(str(image))[:, :, ::-1].copy()
        try:
            _, B = localize(im)
        except ValueError:
            continue
        stats["localized"] += 1
        trueB = np.array(j["T_world_board"])
        trueC = np.array(j["T_world_clock"])
        trueSide = sides(trueB, trueC, "right" if j["tilt"] > 0 else "left")
        stats["near_color_correct"] += int(
            sides(B, trueC, "left")["robot_white"] == trueSide["robot_white"]
        )
        try:
            C, pressed = rocker.predict(im)
            side = sides(B, C, pressed)
            stats["wrist_clock_read"] += 1
            stats["wrist_clock_turn_correct"] += int(
                side["our_turn"] == trueSide["our_turn"]
            )
        except ValueError:
            pass
        z = logits(im, B, model)
        p = decode(z)
        truth = {o["square"]: o for o in j["pieces"]}
        raw = {s: SYMS[k] for s, k in zip(NAMES, z[:, :13].argmax(1))}
        for method, det in [
            ("raw", raw),
            ("kit", {s: o["symbol"] for s, o in p.items()}),
        ]:
            hits = sum(
                det.get(s, ".") == truth.get(s, {}).get("symbol", ".") for s in NAMES
            )
            stats[method + "_squares"] += hits
            stats[method + "_exact"] += int(hits == 64)
        for sq, o in p.items():
            t = truth.get(sq, {})
            if t.get("symbol") != o["symbol"]:
                continue
            dist.append(
                np.linalg.norm(
                    apply(B, [o["x"], o["y"], 0])
                    - apply(np.array(j["T_world_board"]), [*t["xy"], 0])
                )
                * 1000
            )
            if o["symbol"].lower() == "n":
                yaw.append(
                    abs(np.degrees(np.angle(np.exp(1j * (o["yaw"] - t["yaw"])))))
                )
    stats["matched_pieces"] = len(dist)
    stats["matched_knights"] = len(yaw)
    return dict(
        counts=dict(stats),
        center_mm_median_p95_max=np.percentile(dist, [50, 95, 100]).tolist(),
        knight_deg_median_p95_max=np.percentile(yaw, [50, 95, 100]).tolist(),
    )


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), sys.argv[2]), indent=2))
