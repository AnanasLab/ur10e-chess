from trial import *
import search, cProfile, pstats, time
from speed_link import Link

link = Link()
p = cProfile.Profile()
for i in [0, 18, 35, 43, 91, 130]:
    d = load(W / f"latchCross{i:02}.json")
    p.enable()
    search.plan(link, pr.position(d), moves[i], d, {})
    p.disable()
    pstats.Stats(p, stream=open("../../work/speed/plan-profile", "w")).sort_stats(
        "cumtime"
    ).print_stats(30)
