"""Paired raw YOLO / refined scores on the same held-out RGB frames."""

from pathlib import Path
import cv2, numpy as np, vision as v, json, time, argparse, hashlib
from vision_ingest import labels


def examples(src, prefix, manifest):
    cal = json.loads((v.HERE / "vision_cal.json").read_text())
    if manifest:
        for i, line in enumerate(manifest.read_text().splitlines()[:300]):
            if i < 200 and i % 100 >= 10:
                continue
            job = json.loads(line)
            f = src / Path(job["output"]).name
            if not f.exists():
                raise FileNotFoundError(f)
            yield f.name, cv2.imread(str(f))[:, :, ::-1].copy(), cal, *labels(job, cal)
    else:
        for k in ("clock", "board"):
            cal[k] = np.array(cal[k]) - [380, 90]
        for f in sorted(src.glob(prefix + "*.npz")):
            with np.load(f) as d:
                for i, (jpg, y, side) in enumerate(
                    zip(d["jpg"], d["labels"], d["side"])
                ):
                    yield f"{f.stem}:{i}", cv2.imdecode(jpg, 1), cal, y, side


def pct(a):
    if not a:
        return None
    return dict(
        median=float(np.median(a)),
        p95=float(np.percentile(a, 95)),
        maximum=float(np.max(a)),
    )


class Score:
    def __init__(self):
        self.gt = self.pred = self.tp = self.exact = self.joint = 0
        self.err = []
        self.yaw = []
        self.mistakes = {}
        self.bad = []

    def add(self, name, r, y, pitch, clock_ok, raw):
        self.pred += len(r)
        ok = True
        for i, (k, x, y0, c, s, w) in enumerate(y):
            p = r.get(v.NAMES[i], {})
            actual = v.SYMS[int(k)]
            got = p.get("yolo_symbol" if raw else "symbol", ".")
            self.gt += int(k != 0)
            if got != actual:
                ok = False
                key = actual + "->" + got
                self.mistakes[key] = self.mistakes.get(key, 0) + 1
                continue
            if k == 0:
                continue
            self.tp += 1
            xy = (v.XY[i] + np.array([x, y0]) / 10) * pitch
            if not raw:
                self.err.append(1000 * np.linalg.norm(xy - [p["x"], p["y"]]))
                if actual.lower() == "n":
                    a = p["yaw"] - np.arctan2(s, c)
                    self.yaw.append(abs(np.degrees(np.angle(np.exp(1j * a)))))
        self.exact += int(ok)
        self.joint += int(ok and clock_ok)
        if not ok:
            self.bad.append(name)

    def report(self):
        d = dict(
            exact_boards=self.exact,
            exact_with_clock=self.joint,
            true_pieces=self.gt,
            predicted=self.pred,
            correct=self.tp,
            F1=2 * self.tp / (self.gt + self.pred),
            mistakes=self.mistakes,
            failed_frames=self.bad,
        )
        if self.err:
            d.update(
                center_mm=pct(self.err), knights=len(self.yaw), yaw_deg=pct(self.yaw)
            )
        return d


def evaluate(src, prefix, manifest):
    raw = Score()
    refined = Score()
    clock = 0
    ms = []
    failed = {}
    conf = {}
    for name, rgb, cal, y, side in examples(src, prefix, manifest):
        t = time.perf_counter()
        try:
            r = v.detect_yolo(rgb, cal)
        except ValueError as exc:
            failed[name] = str(exc)
            r = dict(pressed="failed", pieces={})
        ms.append((time.perf_counter() - t) * 1000)
        expected = ["left", "right", "unknown"][side]
        ok = r["pressed"] == expected
        clock += int(ok)
        key = expected + "->" + r["pressed"]
        conf[key] = conf.get(key, 0) + 1
        raw.add(name, r["pieces"], y, cal["pitch"], ok, True)
        refined.add(name, r["pieces"], y, cal["pitch"], ok, False)
    weights = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in v.HERE.glob("vision_*.onnx")
    }
    return dict(
        frames=len(ms),
        board_failures=failed,
        clock_correct=clock,
        clock_confusion=conf,
        raw_yolo=raw.report(),
        refined=refined.report(),
        inference_ms=pct(ms),
        weights=weights,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("--prefix", default="test")
    p.add_argument("--manifest", type=Path)
    print(json.dumps(evaluate(**vars(p.parse_args())), indent=2))
