"""Use the same independent pickup and drop search as play."""

from common import *
import real_plan, grasp_angles


def candidates(action, d, allow_offset=True):
    j, seen, s, dst, z = action
    for r in ([0] if z < 0 or not allow_offset else [0, 0.004, 0.007, 0.010, 0.013]):
        for t in np.arange(1 if r == 0 else 16) * np.pi / 8:
            offset = r * np.array([np.cos(t), np.sin(t)])
            proposed = real_plan.one(d, seen, s, dst + offset, z)
            if j["symbol"].lower() in "qk":
                proposed[0]["width"] = 0.027
            for opt in grasp_angles.options(proposed, d["B"]):
                yield opt, offset
