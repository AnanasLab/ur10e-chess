"""Simulation-only placement search. All proposed offsets pass the normal full audit."""

from link import *
import fit, real_plan, grasp_angles


def plan(link, b, move, d, record):
    actions = list(pr.transfers(b, move, d))
    plans = []
    selected = []
    record.update(rejections=[], angles=[], offset_mm=[])
    retry = False
    for i, action in enumerate(actions):
        job, seen, s, dst, z = action
        last = i == len(actions) - 1
        blocked = set()
        for proposed, offset in fit.candidates(action, d, last):
            j = proposed[0]
            deg, turn = j["axis_deg"], j["turn_deg"]
            if deg in blocked:
                continue
            j["defer"] = (
                last or j["symbol"].lower() == actions[i + 1][0]["symbol"].lower()
            )
            try:
                if retry:
                    for n, x in enumerate(selected):
                        link.request("plan", job=x, append=n > 0)
                p = link.request("plan", job=j, append=i > 0)["plan"]
                pr.audit(p, d, seen, s)
                if last:
                    clock = link.request("plan", job=pr.button(d), append=True)["plan"]
                    pr.audit(clock, d, pr.after_placement(proposed))
                plans.append(p)
                selected.append(j)
                actions[i] = proposed
                grasp_angles.propagate(proposed, actions[i + 1 :])
                record["angles"].append(deg)
                record.setdefault("rotations", []).append(turn)
                record["offset_mm"].append((offset * 1000).tolist())
                retry = False
                break
            except (pr.PlanRejected, ValueError) as ex:
                if str(ex).startswith("Контакт lower "):
                    blocked.add(deg)
                record["rejections"].append([s, deg, str(ex)])
                retry = True
        else:
            raise ValueError(f"No clear approach to {s}")
        if len(plans) != i + 1:
            raise ValueError(f"No centred intermediate placement for {s}")
    return actions, plans + [clock]
