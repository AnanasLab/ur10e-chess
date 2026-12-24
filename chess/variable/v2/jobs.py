"""Generate a mixed distribution of overview and freely rotated scenes."""

import sys, json, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import pose, L
from training_layout import place_scene

out = Path("v2/valid")
out.mkdir(exist_ok=True, parents=True)
for line in open("jobs.jsonl"):
    j = json.loads(line)
    if not j["output"].endswith("-wrist.jpg"):
        continue
    i = int(Path(j["output"]).name[:5])
    if i >= int(sys.argv[1]):
        break
    rng = np.random.default_rng(8631 + i)
    B = np.array(j["T_world_board"])
    if i % 2 == 0 and i % 10 != 0:
        B = np.array(L["board"]) @ pose(
            *rng.uniform(-0.027, 0.027, 2), 0, rng.uniform(-0.14, 0.14)
        )
    place_scene(j, B, rng)
    j["output"] = str(out / Path(j["output"]).name)
    (out / f"{i:05}.json").write_text(json.dumps(j))
    print(json.dumps(j))
