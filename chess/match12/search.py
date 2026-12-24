"""Simulation-only placement search. All proposed offsets pass the normal full audit."""

from link import *
import fit, real_plan


def plan(link, b, move, d, record):
    actions = list(pr.transfers(b, move, d))
    plans = []
    selected = []
    record.update(rejections=[], angles=[], offset_mm=[])
    retry = False
    for i, action in enumerate(actions):
        job, seen, s, dst, z = action
        last = i == len(actions) - 1
        for deg, offset in fit.candidates(action, d):
            if not last and np.linalg.norm(offset) > 0:
                break
            proposed = real_plan.one(d, seen, s, dst + offset, z)
            j = proposed[0]
            if j["symbol"].lower() in "qk":
                j["width"] = 0.027
            j.update(
                B=d["B"] @ local(0, 0, 0, np.deg2rad(deg)),
                axis_deg=deg,
                defer=last
                or j["symbol"].lower() == actions[i + 1][0]["symbol"].lower(),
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
                record["angles"].append(deg)
                record["offset_mm"].append((offset * 1000).tolist())
                retry = False
                break
            except (pr.PlanRejected, ValueError) as ex:
                record["rejections"].append([s, deg, str(ex)])
                retry = True
        else:
            raise ValueError(f"No clear approach to {s}")
        if len(plans) != i + 1:
            raise ValueError(f"No centred intermediate placement for {s}")
    return actions, plans + [clock]
