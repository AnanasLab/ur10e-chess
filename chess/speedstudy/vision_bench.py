from view import *
import fast_geometry as geometry, royals, cProfile, pstats
from link import load

cv2.setNumThreads(3)
prof = cProfile.Profile()
for i in range(137):
    tag = f"latchCross{i:02}"
    ims = pair(tag)
    ref = load(W / (tag + ".json"))
    if i in (0, 40, 90, 120):
        prof.enable()
    t = time.perf_counter()
    d = side(geometry.observe(ims, ref["reserved"]))
    u = time.perf_counter()
    d = royals.measured(ims, d)
    v = time.perf_counter()
    if i in (0, 40, 90, 120):
        prof.disable()
        pstats.Stats(prof, stream=open("../../work/speed/profile", "w")).sort_stats(
            "cumtime"
        ).print_stats(30)
    same = all(
        d[k] == ref[k] for k in ["pieces", "stock", "white_turn", "pressed"]
    ) and all(np.array_equal(d[k], ref[k]) for k in ["B", "C", "point"])
    print(
        json.dumps(dict(i=i, geometry=u - t, model=v - u, total=v - t, same=same)),
        flush=True,
    )
