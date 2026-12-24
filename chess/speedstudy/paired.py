from view import *
from score12 import diff
from threaded import parallel, refine
from contextlib import nullcontext

cv2.setNumThreads(3)
data = list(json.loads((ROOT / "variable/v2/archive.json").read_text()).items())
for i in [-1] + list(range(len(data))):
    path, fen = data[max(0, i)]
    ims = [
        cv2.imread(str(ROOT / path.replace("-0.jpg", f"-{j}.jpg")))[:, :, ::-1].copy()
        for j in [0, 1]
    ]
    r = dict(i=i)
    answers = []
    for k in (["serial", "parallel"] if i % 2 == 0 else ["parallel", "serial"]):
        refine._fit.cache_clear()
        t = time.perf_counter()
        try:
            with parallel() if k == "parallel" else nullcontext():
                d = observe(ims)
            answers.append(dump(d))
            r[k + "_exact"] = not diff(chess.Board(fen), d)
        except Exception as e:
            answers.append(str(e))
            r[k + "_error"] = str(e)
        r[k] = time.perf_counter() - t
    r["same"] = answers[0] == answers[1]
    if i >= 0:
        print(dump(r), flush=True)
