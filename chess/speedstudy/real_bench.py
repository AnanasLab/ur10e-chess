from view import *
from score12 import diff
import royals, fast_geometry, cProfile, pstats

cv2.setNumThreads(3)
prof = cProfile.Profile()
for i, (path, fen) in enumerate(
    json.loads((ROOT / "variable/v2/archive.json").read_text()).items()
):
    b = chess.Board(fen)
    ims = [
        cv2.imread(str(ROOT / path.replace("-0.jpg", f"-{j}.jpg")))[:, :, ::-1].copy()
        for j in [0, 1]
    ]
    r = dict(i=i)
    for k, fn in [
        ("play", lambda: observe(ims)),
        ("fast", lambda: royals.measured(ims, side(fast_geometry.observe(ims)))),
    ]:
        if k == "play" and i in (0, 1, 3):
            prof.enable()
        t = time.perf_counter()
        try:
            r[k] = diff(b, fn())
        except Exception as e:
            r[k] = str(e)
        r[k + "_s"] = time.perf_counter() - t
        prof.disable()
    if i in (0, 1, 3):
        pstats.Stats(
            prof, stream=open("../../work/speed/real-profile", "w")
        ).sort_stats("cumtime").print_stats(40)
    print(dump(r), flush=True)
