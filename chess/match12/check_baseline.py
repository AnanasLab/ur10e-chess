from inspect_run import *
from view import observe, pair

link = Link()
for i, (b, ref) in enumerate(references()):
    if i not in (4, 10):
        continue
    d = observe(pair(f"ref{i:02}"), ref["stock"])
    actions, plans = pr.plan_actions(link, pr.position(d), moves[i], d)
    sim = Original(ref, b.turn)
    sim.touches = {}
    r = assess(sim, plans, b, moves[i])
    print(
        i,
        r["contacts"],
        [(s, sim.ids[s], min(v), max(v)) for s, v in sim.touches.items()],
        r["wrong"],
    )
