"""Offline regression on Sorbonne. Supply e4, exd5 and Nf3 chain JSON paths."""
import json
import sys
import numpy as np
from return_path import ReturnPlanner
from driver import Driver


class Commands:
    def command(self, q, body, edge):
        assert ("movej" if edge["phase"] == "joint_return" else "movel") in body


def cases(paths, home):
    for path in paths:
        with open(path) as f:
            plans = json.load(f)
        for plan in plans:
            for e in plan["edges"]:
                if e["phase"] in ("above", "lower", "withdraw", "press"):
                    index = {"withdraw": 0, "lower": len(e["q"])//2, "press": 0}.get(e["phase"], -1)
                    yield e["q"][index], e["pre"]
    rng = np.random.default_rng(451)
    for i in range(513):
        q = home + rng.normal(0, [.72, .60, .65, .82, .83, 1.3])
        if i in (0,1,2,4,5,6,7,8,9,10,23,25,69,457,512):
            yield q, 155


if __name__ == "__main__":
    planner = ReturnPlanner()
    for q, pre in cases(sys.argv[1:], planner.q):
        route = planner.route(q, pre)
        for edge in route:
            np.testing.assert_allclose(edge["q"][0], q, atol=.002)
            Driver.move(Commands(), edge)
            q = edge["q"][-1]
        np.testing.assert_allclose(q, planner.q, atol=.002)
        print([e["phase"] for e in route])
