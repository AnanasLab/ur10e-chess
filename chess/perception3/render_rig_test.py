"""Rerender the existing held-out layouts with calibrated articulation and the same views."""

import argparse
import fcntl
import gzip
import json
import os
from pathlib import Path
import subprocess


def run(experiment, blender):
    repo = Path(__file__).resolve().parents[1]
    root = experiment.resolve() / "rig-test"
    root.mkdir(exist_ok=True)
    with (root / "render.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (root / "complete").exists():
            return
        scenes = set()
        for batch in sorted(experiment.glob("batch-*.jsonl.gz")):
            with gzip.open(batch, "rt") as stream:
                jobs = [j for j in map(json.loads, stream) if j["scene"] % 10 == 1]
            if not jobs:
                continue
            for job in jobs:
                scenes.add(job["scene"])
                job["arm_render"] = "calibrated_link_poses"
                job["output"] = str(root / "frames" / Path(job["output"]).name)
            manifest = root / batch.name
            with gzip.open(manifest, "wt") as stream:
                for job in jobs:
                    print(json.dumps(job), file=stream)
            done = manifest.with_suffix(".rendered")
            if done.exists():
                continue
            command = [str(blender), "-b", str(repo / "variable/v2/LightFit.blend"),
                       "--disable-autoexec", "--python-exit-code", "1", "-P",
                       str(repo / "variable/v2/render_lightfit.py"), "--", "-",
                       "--gpu", "--skip", "--samples", "8"]
            with (root / "render.log").open("ab") as log:
                subprocess.run(command, input="".join(json.dumps(j)+"\n" for j in jobs).encode(),
                               stdout=log, stderr=log, cwd=repo, check=True)
            for job in jobs:
                path = Path(job["output"])
                if not path.is_file() or not path.with_suffix(".npy").is_file():
                    raise RuntimeError(f"Incomplete render {path}")
            done.touch()
        if len(scenes) != 100:
            raise RuntimeError(f"Expected 100 test layouts, found {len(scenes)}")
        marker = root / "complete.tmp"
        marker.write_text(json.dumps({"scenes":len(scenes),"rig":"calibrated_link_poses"}))
        os.replace(marker, root / "complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("blender", type=Path)
    args = parser.parse_args()
    run(args.experiment, args.blender)
