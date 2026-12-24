"""Preserve wrist and arm placement when rendering the second camera."""

from pathlib import Path
import sys, json

cam = json.loads(
    (Path(__file__).resolve().parents[2] / "live/cameras.json").read_text()
)["shoulder_down"]
for i, line in enumerate(open(sys.argv[1])):
    if i % 10:
        continue
    j = json.loads(line)
    j.update(
        view="shoulder_down", T_world_wrist=j["T_world_cam"],
        T_world_cam=cam["T"],
        K=cam["K"],
        size=cam["size"],
        output=j["output"].replace("-wrist.jpg", "-shoulder.jpg"),
    )
    print(json.dumps(j))
