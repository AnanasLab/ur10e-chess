"""Compare the original and corrected rig using paired native renders of identical scenes."""
import json
import sys
from pathlib import Path

import numpy as np


def compare(experiment):
    corrected = experiment / "rig-test"
    expected = json.loads((corrected / "complete").read_text())["scenes"] * 6
    stats = {}
    for path in sorted((corrected / "frames").glob("*.npy")):
        if path.stem.endswith(".mesh"):
            continue
        old = np.load(experiment / "frames" / path.name)
        new = np.load(path)
        view = path.stem.split("-", 1)[1]
        counts = stats.setdefault(view, dict(frames=0, changed_arm=0, changed_board=0,
                                             changed_clock=0, changed_pieces=0, changed_obstacle=0,
                                             piece_pixels=0, changed_piece_pixels=0))
        counts["frames"] += 1
        changed = old != new
        before, after = old[changed], new[changed]
        for key, ids in [("arm", (5,)), ("clock", (3, 4)), ("board", (1, 2)), ("obstacle", (6,))]:
            counts["changed_" + key] += int(np.isin(before, ids).any() or np.isin(after, ids).any())
        pieces = (before >= 10) | (after >= 10)
        counts["changed_pieces"] += int(pieces.any())
        counts["changed_piece_pixels"] += int(pieces.sum())
        counts["piece_pixels"] += int(np.count_nonzero((old >= 10) | (new >= 10)))
    assert sum(v["frames"] for v in stats.values()) == expected
    return dict(paired_native_frames=expected, views=stats)


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1])), indent=2))
