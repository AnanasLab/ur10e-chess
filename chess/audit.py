"""Independent contact audit of a saved trajectory at its native 50 Hz."""

import sys, json
from pathlib import Path
import numpy as np, mujoco as mj
from scene import build, B, arm


def audit(path):
    log = json.loads((path / "run.json").read_text())
    trace = np.load(path / "trace.npz")
    q = trace["q"]
    dt = float(trace["dt"])
    m, d, _, pieces = build(log["seed"], log["fen"])
    m.opt.enableflags = 0
    pads = {m.geom(k).id for k in arm.PAD_NAMES}
    moves = [t for row in log["moves"] for t in row["transfers"]]
    carries = [e for e in log["events"] if e["phase"] == "carry"]
    assert len(carries) == len(moves)
    rows = []
    for t, e in zip(moves, carries):
        body = m.body(t["body"]).id
        assert m.jnt_type[m.body_jntadr[body]] == mj.mjtJoint.mjJNT_FREE
        assert all(m.eq_type != mj.mjtEq.mjEQ_WELD)
        n = both = 0
        other = set()
        heights = []
        for frame in q[int(e["start"] / dt) : int(e["end"] / dt)]:
            d.qpos[:] = frame
            mj.mj_fwdPosition(m, d)
            touched = set()
            for g, h in d.contact.geom:
                if m.geom_bodyid[h] == body:
                    g, h = h, g
                if m.geom_bodyid[g] != body:
                    continue
                if h in pads:
                    touched.add(h)
                else:
                    other.add(m.geom(h).name)
            n += 1
            both += touched == pads
            heights.append(float(1000 * ((d.xpos[body] - B[:3, 3]) @ B[:3, 2])))
        rows.append(
            dict(
                body=t["body"],
                samples=n,
                bilateral=both,
                other=sorted(other),
                min_base_mm=min(heights),
            )
        )
    summary = dict(
        hz=1 / dt,
        transfers=len(rows),
        samples=sum(r["samples"] for r in rows),
        bilateral=sum(r["bilateral"] for r in rows),
        other_contacts=sum(bool(r["other"]) for r in rows),
        min_base_mm=min(r["min_base_mm"] for r in rows),
    )
    print(path, summary, flush=True)
    (path / "contact-audit.json").write_text(
        json.dumps(dict(summary=summary, rows=rows), indent=2)
    )


if __name__ == "__main__":
    for p in sys.argv[1:]:
        audit(Path(p))
