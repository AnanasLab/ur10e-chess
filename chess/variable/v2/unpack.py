"""Prepare training jobs, optionally reproducing the historical clock poses."""

import argparse, gzip, json
from pathlib import Path
import numpy as np
from bounds import collision
from training_layout import place_scene

parser = argparse.ArgumentParser()
parser.add_argument("folder", type=Path)
parser.add_argument("--historical", action="store_true", help="Replay original frozen poses")
args = parser.parse_args()
folder = args.folder
folder.mkdir(parents=True, exist_ok=True)
with gzip.open(Path(__file__).with_name("scenes.jsonl.gz"), "rt") as stream:
    for i, line in enumerate(stream):
        j = json.loads(line)
        if not args.historical:
            place_scene(j, np.array(j["T_world_board"]), np.random.default_rng(8631 + i))
        issue = collision(np.array(j["T_world_board"]), np.array(j["T_world_clock"]))
        if issue:
            raise ValueError((i, issue))
        j["output"] = str(folder / f"{i:05}-wrist.jpg")
        row = json.dumps(j)
        (folder / f"{i:05}.json").write_text(row)
        print(row)
