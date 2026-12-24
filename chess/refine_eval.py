"""Reproduce the two-view detector check. No hardware connection is used."""

import argparse, json, hashlib
from pathlib import Path
import cv2, numpy as np
import vision as v
import refine as f

HERE = Path(__file__).parent
CAL = json.loads((HERE / "vision_cal.json").read_text())
CAM = json.loads((HERE / "refine_camera.json").read_text())


def render(folder, count, seed):
    import scene as s

    T = np.array(CAM["T"])
    K = np.array(CAM["K"])
    m, d, _, pieces = s.build()
    i = m.camera("overview").id
    m.cam_fovy[i] = np.degrees(2 * np.arctan(540 / K[1, 1]))
    m.vis.global_.offwidth = 1920
    m.vis.global_.offheight = 1080
    rng = np.random.default_rng(seed)
    with s.mj.Renderer(m, 1080, 1920) as shoulder, s.mj.Renderer(m, 720, 1280) as wrist:
        for j in range(count):
            ids = rng.permutation(list(pieces))
            squares = rng.permutation(v.NAMES)
            n = [32, 26, 18][j % 3]
            truth = {}
            for idx, (name, square) in enumerate(zip(ids, squares)):
                p = s.xy(square) + rng.uniform(-0.003, 0.003, 2)
                yaw = rng.uniform(-np.pi, np.pi)
                t = s.B @ s.local(*p, 0 if idx < n else -1, yaw)
                d.joint(name + "_free").qpos[:] = np.r_[
                    t[:3, 3], np.roll(s.Rotation.from_matrix(t[:3, :3]).as_quat(), 1)
                ]
                if idx < n:
                    truth[square] = dict(symbol=pieces[name], xy=p.tolist(), yaw=yaw)
            s.mj.mj_forward(m, d)
            d.cam_xpos[i] = T[:3, 3]
            d.cam_xmat[i] = (T[:3, :3] @ np.diag([1, -1, -1])).ravel()
            s.save(folder / f"{j}w.png", s.snap(wrist, d))
            img = s.snap(shoulder, d, "overview")
            fx = K[0, 0] / K[1, 1]
            img = cv2.warpAffine(
                img,
                np.array([[fx, 0, K[0, 2] - 959.5 * fx], [0, 1, K[1, 2] - 539.5]]),
                (1920, 1080),
            )
            s.save(folder / f"{j}s.png", img)
            (folder / f"{j}.json").write_text(json.dumps(truth))


def one(rgb, shoulder, distorted):
    chips = v.patches(rgb, CAL)[0]
    prior = v.detect_yolo(rgb)
    yield "yolo", prior
    yield "wrist", f.refine(chips, prior)
    yield "both", f.refine(chips, prior, shoulder, distorted)


def evaluate(folder, count):
    records = []
    for j in range(count):
        rgb = cv2.imread(str(folder / f"{j}w.png"))[:, :, ::-1]
        shoulder = cv2.imread(str(folder / f"{j}s.png"))[:, :, ::-1]
        truth = json.loads((folder / f"{j}.json").read_text())
        for mode, obs in one(rgb, shoulder, False):
            p = obs["pieces"]
            bad = []
            xy = []
            yaw = []
            for square in sorted(set(p) | set(truth)):
                k = truth.get(square, {}).get("symbol", ".")
                got = p.get(square, {}).get("symbol", ".")
                if k != got:
                    bad.append([square, k, got])
                    continue
                xy.append(
                    float(
                        np.linalg.norm(
                            np.array(truth[square]["xy"])
                            - [p[square]["x"], p[square]["y"]]
                        )
                        * 1000
                    )
                )
                if k.lower() == "n":
                    yaw.append(
                        float(
                            abs(
                                np.degrees(
                                    np.angle(
                                        np.exp(
                                            1j
                                            * (p[square]["yaw"] - truth[square]["yaw"])
                                        )
                                    )
                                )
                            )
                        )
                    )
            records.append(
                dict(
                    j=j,
                    mode=mode,
                    gt=len(truth),
                    pred=len(p),
                    errors=bad,
                    xy=xy,
                    yaw=yaw,
                )
            )
    return records


def summary(records):
    answer = {}
    for mode in ("yolo", "wrist", "both"):
        rows = [r for r in records if r["mode"] == mode]
        xy = [x for r in rows for x in r["xy"]]
        yaw = np.array([x for r in rows for x in r["yaw"]])

        def stats(x):
            return (
                dict(
                    zip(
                        ("median", "p95", "max"),
                        np.percentile(x, [50, 95, 100]).tolist(),
                    )
                )
                if len(x)
                else {}
            )

        answer[mode] = dict(
            frames=len(rows),
            exact_positions=sum(not r["errors"] for r in rows),
            gt=sum(r["gt"] for r in rows),
            detected=sum(r["pred"] for r in rows),
            correct=len(xy),
            center_mm=stats(xy),
            knights=len(yaw),
            directed_deg=stats(yaw),
            axis_deg=stats(np.minimum(yaw, 180 - yaw)),
        )
    return answer


def annotate(rgb, result, path):
    h = cv2.getPerspectiveTransform(np.float32(result["corners"]), v.CORNERS * 2)
    img = cv2.warpPerspective(rgb, h, (1024, 1024))
    for key, p in result["pieces"].items():
        xy = np.array([p["x"], p["y"]]) / f.a.PITCH
        pt = np.int32(np.round((xy * [1, -1] + 4) * 128))
        color = (35, 220, 192)
        cv2.circle(
            img, pt, round(p["diameter"] * 64 / f.a.PITCH[0]), color, 2, cv2.LINE_AA
        )
        cv2.drawMarker(img, pt, color, cv2.MARKER_CROSS, 12, 2)
        if p["symbol"].lower() == "n":
            end = pt + np.int32(48 * np.array([np.cos(p["yaw"]), -np.sin(p["yaw"])]))
            cv2.arrowedLine(img, pt, end, (255, 97, 46), 4, cv2.LINE_AA, tipLength=0.3)
        origin = np.int32((v.XY[v.NAMES.index(key)] * [1, -1] + 3.5) * 128) + [5, 26]
        for c, w in [((12, 23, 33), 5), ((255, 255, 255), 2)]:
            cv2.putText(
                img,
                p["symbol"],
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                c,
                w,
                cv2.LINE_AA,
            )
    cv2.imwrite(str(path), img[:, :, ::-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=8149)
    parser.add_argument("--existing", action="store_true")
    parser.add_argument("--real", nargs=2, metavar=("WRIST", "SHOULDER"))
    args = parser.parse_args()
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=True)
    # Load both models before rendering to avoid mixing changing checkpoints.
    v.yolo_net()
    v.nets()
    report = dict(
        weights_sha256=hashlib.sha256(
            (HERE / "vision_yolo.onnx").read_bytes()
        ).hexdigest(),
        grid_sha256=hashlib.sha256(
            (HERE / "vision_grid.onnx").read_bytes()
        ).hexdigest(),
    )
    if args.real:
        rgb, shoulder = [cv2.imread(p)[:, :, ::-1] for p in args.real]
        report["observations"] = dict(one(rgb, shoulder, True))
        annotate(rgb, report["observations"]["both"], folder / "real-fit.jpg")
    else:
        if not args.existing:
            render(folder, args.count, args.seed)
        records = evaluate(folder, args.count)
        report.update(seed=args.seed, summary=summary(records), records=records)
    (folder / "refine-report.json").write_text(json.dumps(report, indent=2))
    print(report.get("summary", "Wrote observations and overlay"))


if __name__ == "__main__":
    main()
