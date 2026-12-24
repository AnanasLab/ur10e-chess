import sys, json, traceback
from batch_plan import Batch as Plan
import flow

p = Plan()
last = None
for line in sys.stdin:
    try:
        r = json.loads(line)
        last = p.make(r["job"], last if r["append"] else None)
        for e in last["edges"]:
            if "dt" in e:
                assert flow.script(e).count("follow_sample(") == len(
                    e["q"]
                ) - 1 + round(flow.SETTLE / flow.DT)
        print(json.dumps(dict(plan=last), default=lambda v: v.tolist()), flush=True)
    except Exception as ex:
        traceback.print_exc()
        print(json.dumps(dict(rejected=str(ex))), flush=True)
