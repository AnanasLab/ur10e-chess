import time, copy, json, sys
from batch_plan import Batch, Plan

planners = [Plan(), Batch()]
for line in sys.stdin:
    i, jobs = json.loads(line)
    ans = []
    times = []
    for n in [i % 2, 1 - i % 2]:
        p = planners[n]
        prev = None
        out = []
        t = time.perf_counter()
        try:
            for j in copy.deepcopy(jobs):
                prev = p.make(j, prev)
                out.append(prev)
        except ValueError as ex:
            out.append(str(ex))
        times.append(time.perf_counter() - t)
        ans.append(json.dumps(out, default=lambda v: v.tolist(), sort_keys=True))
    print(
        json.dumps(
            dict(
                i=i,
                base=times[i % 2],
                batch=times[1 - i % 2],
                identical=ans[0] == ans[1],
                ok=isinstance(out[-1], dict),
            )
        ),
        flush=True,
    )
