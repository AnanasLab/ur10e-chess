"""Render both rocker states for the same held-out pose, lighting and chess position."""

from pathlib import Path
import json, sys, numpy as np

cam = json.loads(
    (Path(__file__).resolve().parents[2] / "live/cameras.json").read_text()
)["shoulder_down"]
for i, line in enumerate(open(sys.argv[1])):
    if i % 10:
        continue
    for name, tilt in [("left", -0.0751), ("right", 0.0751)]:
        j = json.loads(line)
        folder = Path(sys.argv[2]) / name
        folder.mkdir(parents=True, exist_ok=True)
        j.update(tilt=tilt, output=str(folder / f"{i:05}-wrist.jpg"))
        (folder / f"{i:05}.json").write_text(json.dumps(j))
        print(json.dumps(j))
        j.update(
            view="shoulder_down", T_world_wrist=j["T_world_cam"],
            T_world_cam=cam["T"],
            K=cam["K"],
            size=cam["size"],
            output=str(folder / f"{i:05}-shoulder.jpg"),
        )
        print(json.dumps(j))
