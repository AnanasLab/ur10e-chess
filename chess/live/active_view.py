"""Plan board and knight observations in camera coordinates on the real rig."""
import numpy as np
from basketball_policy.model import fk, inv
from camera_rig import CALIBRATIONS
from hardware import home
from return_path import ReturnPlanner
from turn_view import targets
import flow


def parents(q):
    tool, frames, _ = fk(np.asarray(q))
    return {"tool0": tool, "shoulder_link": frames[1]}


# T is the measured optical frame at home. Move each mount with its own link.
REFERENCE = parents(home["q"])
MOUNTS = {name: inv(REFERENCE[c["parent"]]) @ np.array(c["T"])
          for name, c in CALIBRATIONS.items() if c["parent"]}


def camera_poses(q):
    links = parents(q)
    return {name: links[c["parent"]] @ MOUNTS[name] if c["parent"] else np.array(c["T"])
            for name, c in CALIBRATIONS.items()}


class ViewPlanner(ReturnPlanner):
    def observation(self, q, pre, B, kind, xy=None):
        self.pre = int(pre)
        q = np.array(q)
        current = camera_poses(q)["wrist"]
        reasons = []
        for target in targets(np.asarray(B), current, kind, xy):
            if np.linalg.norm(current - target) < .001:
                return None
            try:
                goal = target @ inv(MOUNTS["wrist"]) @ self.offset
                # Check the arm, camera, tool and swept gripper over the full
                # occupied height of the table, including smoothed samples.
                e = self.edge(q, goal, "return")
                e["pre"] = self.pre
                if len(e["q"]) == 2:
                    e["q"] = np.linspace(*e["q"], 3)
                return flow.join(self, [e], "return")
            except (ValueError, np.linalg.LinAlgError) as exc:
                reasons.append(str(exc))
        raise ValueError(f"Недоступен ракурс {kind}. " + " / ".join(reasons))
