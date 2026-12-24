"""Offline regression on local stand recordings. No controller or camera device opens."""
import argparse, contextlib, json, os, sys, time
from pathlib import Path
sys.path.append(os.environ["CHESS_ML_LIB"])
import cv2, chess
from multiview import OverviewPerception
from camera_rig import DEVICES, OVERVIEW
from types import SimpleNamespace
from position import resolve, raw
from active_view import camera_poses
from hardware import home


def video(path):
    events = [json.loads(row) for row in (path / "moves.jsonl").read_text().splitlines()]
    devices = {r["serial"]: r for r in events if r["event"] == "camera"}
    for i, row in enumerate(r for r in events if r["event"] == "snapshot"):
        result = []
        for j in OVERVIEW:
            source = devices[DEVICES[j]["serial"]]
            cap = cv2.VideoCapture(str(path / (source["name"] + ".mp4")))
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, round(row["video_s"] * source["profile"][2]))
                ok, im = cap.read()
                assert ok
                result.append(cv2.rotate(im, cv2.ROTATE_180) if source["rotated_180"] else im)
            finally:
                cap.release()
        yield f"{path.name}-{i}", home["q"], result, i


def snapshots(paths):
    for path in paths:
        d = json.loads(path.read_text())
        yield path.parent.name, d["view_q"], [cv2.imread(str(path.with_name(path.stem+f"-{i}.jpg")))
                                              for i in range(4)], 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--snapshots", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    feeds = [SimpleNamespace(i=i) for i in OVERVIEW]
    results = []
    with contextlib.closing(OverviewPerception()) as model:
        for name, q, frames, i in [*video(args.video), *snapshots(args.snapshots)]:
            start = time.monotonic()
            poses = camera_poses(q)
            search = model.observe(feeds, frames, poses=poses, mode="search")
            reply = model.observe(feeds, frames, poses=poses, turn_clock=search.get("clock"))
            expected = chess.Board()
            if i == 1:
                expected.push_uci("e2e4")
            scene = reply.get("scene", {})
            b, reason = resolve(scene,chess.Board()) if scene else (None,reply.get("reason"))
            row = dict(name=name, ok=b==expected, reason=reason, elapsed=time.monotonic()-start,
                       raw={k:o["symbol"] for k,o in scene.get("pieces",{}).items()}==raw(expected),
                       clock=scene.get("white_turn")==expected.turn, method=scene.get("clock_method"),
                       duplicates=scene.get("duplicates"), merged=scene.get("merged"), clashes=scene.get("clashes"))
            results.append(row)
            print(json.dumps(row),flush=True)
    assert all(r["ok"] and r["clock"] for r in results)


if __name__=="__main__":
    main()
