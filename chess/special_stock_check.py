"""Replay archived RGB through table identification without stepping any simulation."""

from pathlib import Path
import cv2, json, numpy as np
import table

ROOT = Path(__file__).resolve().parent / "evidence"


def check():
    delta = []
    count = objects = 0
    for case in ("mate", "budapest", "duel", "promotion"):
        path = ROOT / case
        for obs in json.loads((path / "run.json").read_text())["observations"]:
            frame = path / f"view-{obs['ply']:03}.png"
            if not frame.is_file() or "stock" not in obs or "board_pose" not in obs:
                continue
            got = table.identify(
                cv2.cvtColor(cv2.imread(str(frame)), cv2.COLOR_BGR2RGB),
                np.array(obs["board_pose"]),
                np.array(obs["clock_pose"]),
            )
            old = obs["stock"]
            count += 1
            objects += len(old)
            if len(old) != len(got) or any(
                a["symbol"] != b["symbol"]
                or not np.allclose(
                    [a["x"], a["y"], a["yaw"]], [b["x"], b["y"], b["yaw"]], atol=1.0e-7
                )
                for a, b in zip(old, got)
            ):
                delta.append(dict(frame=str(frame.relative_to(ROOT)), old=old, new=got))
    result = dict(frames=count, objects=objects, changes=delta)
    (ROOT / "special" / "stock-replay.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    check()
