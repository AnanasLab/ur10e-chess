"""Independent 25 Hz screen of the recorded MuJoCo replay against live limits."""

from common import *
from physics import model
from scipy.spatial import cKDTree
import time


def check(name, i, m, d, qids):
    tag = f"{name}{i:02}"
    trace = np.load(W / (tag + ".npy"))
    qs = trace[:, qids]
    tracks = []
    joints = []
    for p in json.loads((W / (tag + ".plan")).read_text()):
        for e in p["edges"]:
            joints.extend(e["q"])
            tracks.append(
                np.asarray(e["xyz"] if "xyz" in e else [e["start"][:3], e["goal"][:3]])
            )
    xyz = []
    for row in trace:
        d.qpos[:] = row
        mj.mj_kinematics(m, d)
        xyz.append(d.body("tcp").xpos.copy())
    xyz = np.array(xyz)
    gaps = np.full(len(trace), np.inf)
    for path in tracks:
        a = path[:-1]
        v = np.diff(path, axis=0)
        length = np.maximum(np.sum(v * v, axis=1), 1e-18)
        for start in range(0, len(trace), 50):
            delta = xyz[start : start + 50, None, :] - a
            t = np.clip(np.sum(delta * v, axis=2) / length, 0, 1)
            dist = np.linalg.norm(delta - v * t[:, :, None], axis=2).min(axis=1)
            gaps[start : start + 50] = np.minimum(gaps[start : start + 50], dist)
    return dict(
        i=i,
        tcp_m_s=np.linalg.norm(np.diff(xyz, axis=0), axis=1).max() / 0.04,
        joint_deg_s=np.degrees(abs(np.diff(qs, axis=0)).max() / 0.04),
        path_mm=1000 * gaps.max(),
        branch_rad=cKDTree(joints).query(qs, p=np.inf)[0].max(),
    )


if __name__ == "__main__":
    name = sys.argv[1]
    m = model()
    d = mj.MjData(m)
    qids = arm.Arm(m, d, N).q
    n = 0
    while True:
        p = D / (name + ".partial")
        rows = list(
            map(
                json.loads,
                (p if p.exists() else D / (name + ".jsonl")).read_text().splitlines(),
            )
        )
        for r in rows[n:]:
            if r.get("ok"):
                print(dump(check(name, n, m, d, qids)), flush=True)
            n += 1
        if not p.exists():
            break
        time.sleep(3)
