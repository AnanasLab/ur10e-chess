"""Simulation-only placement search. All proposed offsets pass the normal full audit."""

from link import *
import fit, real_plan, grasp_angles


class HigherRoute(Exception):
    pass


def plan(links, b, move, d, record):
    import search

    try:
        record["route"] = "short"
        return short(links[0], b, move, d, record)
    except (HigherRoute, ValueError) as ex:
        record["route"] = "original"
        record["short_reason"] = str(ex)
        record["short_rejections"] = record.get("rejections", [])
        record["rotations"] = []
        try:
            return search.plan(links[1], b, move, d, record)
        except (ValueError,pr.PlanRejected):
            import adaptive
            record["route"]="short_exhaustive"
            record["rotations"]=[]
            return adaptive.short(links[0],b,move,d,record)


def short(link, b, move, d, record):
    actions = list(pr.transfers(b, move, d))
    plans = []
    selected = []
    record.update(rejections=[], angles=[], offset_mm=[])
    retry = False
    for i, action in enumerate(actions):
        job, seen, s, dst, z = action
        last = i == len(actions) - 1
        blocked = set()
        conflicts=set()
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
                    if str(ex) in conflicts:
                        raise HigherRoute(str(ex)) from ex
                    conflicts.add(str(ex))
                    blocked.add(deg)
                else:
                    raise HigherRoute(str(ex)) from ex
                record["rejections"].append([s, deg, str(ex)])
                retry = True
        else:
            raise ValueError(f"No clear approach to {s}")
        if len(plans) != i + 1:
            raise ValueError(f"No centred intermediate placement for {s}")
    return actions, plans + [clock]
