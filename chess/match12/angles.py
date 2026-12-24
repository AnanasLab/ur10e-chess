"""Experimental, simulation only. Search grasp directions in the board plane."""

from link import *
from real_plan import transfers, button, audit


def options(job):
    k = job["symbol"].lower()
    j = dict(job)
    if k in "qk":
        j["width"] = 0.027
    for lift in (0, 0.025):
        for deg in ([0] if k == "n" else [0, -90, 90, -45, 45, -65, 65]):
            # Hardware uses the first column as the jaw axis, the third as vertical.
            # All src/dst points are already expressed in the base frame.
            yield dict(
                j,
                B=j["B"] @ local(0, 0, 0, np.deg2rad(deg)),
                high=j["high"] + lift,
                axis_deg=deg,
            )


def plan(link, b, move, d, record):
    rejected = []
    record["rejections"] = []
    while True:
        actions = list(transfers(b, move, dict(d, excluded=rejected)))
        stages = [(j, seen, s) for j, seen, s, _, _ in actions]
        for i, (job, _, _) in enumerate(stages):
            job["defer"] = (
                i == len(stages) - 1
                or job["symbol"].lower() == stages[i + 1][0]["symbol"].lower()
            )
        stages.append((button(d), pr.after_placement(actions[-1]), None))
        plans = []
        selected = []
        for i, (job, seen, s) in enumerate(stages):
            for j in (options(job) if s else [job]):
                try:
                    if i and retry:
                        for n, x in enumerate(selected):
                            link.request("plan", job=x, append=n > 0)
                    p = link.request("plan", job=j, append=i > 0)["plan"]
                    audit(p, d, seen, s)
                    plans.append(p)
                    selected.append(j)
                    retry = False
                    break
                except (pr.PlanRejected, ValueError) as ex:
                    record["rejections"].append([s, j.get("axis_deg"), str(ex)])
                    retry = True
            else:
                break
        if len(plans) == len(stages):
            record["angles"] = [x.get("axis_deg") for x in selected[:-1]]
            return actions, plans
        parking = next((x for x in actions if x[4] < 0), None)
        if parking is None:
            raise ValueError(record["rejections"][-1])
        rejected.append(parking[3])
