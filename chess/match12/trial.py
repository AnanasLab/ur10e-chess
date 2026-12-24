from link import *
from physics import Sim
from score12 import diff
import time, traceback


def assess(sim, plans, b, move):
    t = time.monotonic()
    result = sim.execute(plans)
    result["physics_wall"] = time.monotonic() - t
    after = b.copy()
    after.push(move)
    result["wrong"] = diff(after, result)
    result["clock_ok"] = bool((1 if after.turn else -1) * result["tilt"] > 0.045)
    result["ok"] = (
        not (result["wrong"] or result["bad"] or result["contacts"])
        and result["clock_ok"]
    )
    return result


if __name__ == "__main__":
    link = Link()
    done = (
        {json.loads(l)["i"] for l in (D / "independent.jsonl").read_text().splitlines()}
        if (D / "independent.jsonl").exists()
        else set()
    )
    for i, (b, ref) in enumerate(references()):
        if i >= 66:
            break
        if i in done:
            continue
        tag = f"ref{i:02}"
        path = W / f"{tag}-metric.json"
        while (
            not path.exists()
            and len((D / "vision.jsonl").read_text().splitlines()) <= i
        ):
            time.sleep(0.4)
        if not path.exists():
            continue
        d = load(path)
        move = moves[i]
        r = dict(i=i, san=b.san(move), vision=diff(b, d))
        try:
            t = time.monotonic()
            cache = W / f"p{i}.json"
            if cache.exists():
                plans = json.loads(cache.read_text())
            else:
                actions, plans = pr.plan_actions(link, pr.position(d), move, d)
                cache.write_text(dump(plans))
            r["plan_s"] = time.monotonic() - t
            sim = Sim(ref, b.turn)
            r.update(assess(sim, plans, b, move))
            np.save(W / f"trace{i}", sim.trace)
        except Exception as ex:
            r["error"] = str(ex)
            traceback.print_exc()
        with (D / "independent.jsonl").open("a") as f:
            print(dump(r), file=f)
        print(dump({k: v for k, v in r.items() if k != "pieces"}), flush=True)
