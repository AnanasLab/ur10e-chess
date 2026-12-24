"""Upper bound for uniformly compressing each existing free-motion block in time."""

from metrics import *
from collections import Counter

data = []
for i in range(136):
    blocks = []
    for p in json.loads((W / f"latchCross{i:02}.plan").read_text()):
        for e in p["edges"]:
            if "dt" not in e:
                continue
            k = dict(
                tcp=e["peak_tcp"] / 0.282,
                acc=np.sqrt(e["peak_accel"] / 0.6),
                joint=e["peak_joint_deg"] / 45,
            )
            gain = lambda speed, acc: (e["seconds"] - 0.096) * (
                1
                - max(e["peak_tcp"] / speed, np.sqrt(e["peak_accel"] / acc), k["joint"])
            )
            blocks.append(
                dict(
                    tcp30=gain(0.30, 0.60),
                    acc90=gain(0.282, 0.90),
                    both=gain(0.30, 0.90),
                    phase=e["phase"],
                    limit=max(k, key=k.get),
                    saved=(e["seconds"] - 0.096) * (1 - max(k.values())),
                )
            )
    data.append(dict(i=i, blocks=blocks))
(S / "limits.json").write_text(json.dumps(data))
print(
    Counter(b["limit"] for r in data for b in r["blocks"]),
    sum(b["saved"] for r in data for b in r["blocks"]) / 136,
)
