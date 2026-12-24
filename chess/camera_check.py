"""Score stationary camera pairs. Ground truth is used only after inference."""

from pathlib import Path
import json, cv2, numpy as np, chess
import vision, refine
from players import expected, diff, symbols


def read(p):
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def check(path):
    cal = json.loads((vision.HERE / "vision_cal.json").read_text())
    rows = []
    for f in sorted(path.glob("*2.png")):
        other = f.with_name(f.name[:-5] + "3.png")
        if not other.exists():
            continue
        rgb = read(f)
        shoulder = read(other)
        raw = vision.detect_yolo(rgb)
        chips, _, corners = vision.patches(rgb, cal)
        one = refine.refine(chips, raw)
        two = refine.refine(chips, raw, shoulder=shoulder, distorted=True)
        truth = expected(chess.Board())
        row = dict(frame=f.name, pressed=raw["pressed"], pieces=two["pieces"])
        for k, o in [("yolo", raw), ("wrist", one), ("both", two)]:
            got = symbols(o["pieces"])
            row[k] = dict(
                correct=sum(got.get(s) == v for s, v in truth.items()),
                errors=diff(got, truth),
            )
        rows.append(row)
        print(
            f.name,
            [row[k]["correct"] for k in ("yolo", "wrist", "both")],
            row["pressed"],
            flush=True,
        )
        if f.name == "live2.png":
            H = cv2.getPerspectiveTransform(vision.CORNERS, np.float32(corners))
            for s, o in two["pieces"].items():
                u, v = (
                    vision.project(
                        H,
                        [
                            [
                                256 + o["x"] * 64 / cal["pitch"][0],
                                256 - o["y"] * 64 / cal["pitch"][1],
                            ]
                        ],
                    )[0]
                    .round()
                    .astype(int)
                )
                col = (63, 255, 170) if o["symbol"] == truth.get(s) else (255, 85, 85)
                cv2.circle(rgb, (u, v), 13, col, 1, cv2.LINE_AA)
                for color, th in [((0, 0, 0), 4), (col, 1)]:
                    cv2.putText(
                        rgb,
                        o["symbol"],
                        (u - 6, v + 5),
                        0,
                        0.52,
                        color,
                        th,
                        cv2.LINE_AA,
                    )
            cv2.imwrite(str(path / "annotated.jpg"), rgb[85:530, 365:955, ::-1])
    (path / "scores.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    check(vision.HERE / "evidence/cameras")
