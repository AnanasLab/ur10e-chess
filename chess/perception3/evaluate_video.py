"""Score the original stand's unmodified MP4s at marked pre-move observations."""

from pathlib import Path
import argparse, json, time
import cv2, chess
from scenes import cams
from recorded_views import calibrated_view, recording_devices
from position import resolve, raw

SESSIONS = [
    "20261211-002259-game6-3534716",
    "20261211-003656-game6-3543248",
    "20261211-004215-game6-3547000",
]
HELDOUT = [
    "20261210-212636-game11-3442632", "20261210-221651-game11-3469277",
    "20261211-000622-game11-3524116", "20261211-001548-game11-3530282",
]


def windows(lines):
    snap = None
    for line in lines:
        if not line.strip():
            continue
        e = json.loads(line)
        if e["event"] == "snapshot":
            snap = e
        if e["event"] == "ply" and e.get("status") == "planned" and snap is not None:
            yield int(e["ply"]) - 1, chess.Board(e["fen"]), float(snap["video_s"])
            snap = None
        if e["event"] in ("move", "press"):
            snap = None


def frames(folder, t, caps):
    result = []
    devices = recording_devices(folder)
    for name, cap in caps.items():
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(t * fps)))
        ok, img = cap.read()
        if not ok:
            continue
        device = devices.get(name, {})
        result.append(calibrated_view(name, img, serial=device.get("serial"),
                                      rotated_180=device.get("rotated_180", name in ("left", "right"))))
    return result


def run(path, w, out, device, sessions=SESSIONS):
    from engine import Engine
    model = Engine(w / "A/checkpoint_best_total.pth", w / "B.pt", device=device)
    rows = []
    missing = []
    for s in sessions:
        d = path / s
        if not (d / "moves.jsonl").exists():
            missing.append(s)
            continue
        caps = {
            c: cv2.VideoCapture(str(d / (c + ".mp4")))
            for c in cams
            if (d / (c + ".mp4")).exists()
        }
        last = chess.Board()
        try:
            for i, b, t in windows((d / "moves.jsonl").read_text().splitlines()):
                r = dict(session=s, expected_ply=i, video_s=t)
                start = time.monotonic()
                try:
                    views = frames(d, t, caps)
                    r["views"] = [c["camera"] for c, im in views]
                    if not views:
                        raise ValueError("no calibrated frame")
                    scene = model.observe(views)
                    ex = {
                        chess.square_name(k): p.symbol()
                        for k, p in b.piece_map().items()
                    }
                    got = {k: o["symbol"] for k, o in scene["pieces"].items()}
                    r["head_comparison"]={s:o["evidence"] for s,o in scene["pieces"].items() if "evidence" in o}
                    r.update(
                        wrong={
                            k: [ex.get(k), got.get(k)]
                            for k in sorted(set(ex) | set(got))
                            if ex.get(k) != got.get(k)
                        },
                        clock=scene.get("clock_error", "readable"),
                        clock_method=scene.get("clock_method"),
                        turn_ok=bool(scene.get("white_turn") == b.turn),
                    )
                    decision, reason = resolve(scene, last)
                    if decision is None:
                        r["history_error"] = reason
                    else:
                        r["history_correct"] = raw(decision) == ex and decision.turn == b.turn
                        last = decision
                    r["timings_s"] = scene.get("timings_s", {})
                except (ValueError, RuntimeError, cv2.error) as e:
                    r["error"] = str(e)
                r["seconds"] = time.monotonic() - start
                rows.append(r)
        finally:
            for cap in caps.values():
                cap.release()
    out.write_text(
        json.dumps(
            dict(
                mode="trained_cascade_on_recorded_mp4",
                reference="Logged pre-move FEN associated with the last snapshot before the planned marker. Compressed camera video, no physical survey.",
                missing=missing,
                rows=rows,
                sessions=sessions,
            ),
            indent=2,
        )
    )
    if missing or not rows:
        raise ValueError("archive incomplete: " + str(missing))
    print(
        "recorded MP4 observations",
        len(rows),
        "exact position and turn",
        sum(r.get("wrong") == {} and r.get("turn_ok", False) for r in rows),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("archive", type=Path)
    a.add_argument("weights", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--device", default="cuda")
    a.add_argument("--held-out", action="store_true")
    v = a.parse_args()
    run(v.archive, v.weights, v.out, v.device, HELDOUT if v.held_out else SESSIONS)
