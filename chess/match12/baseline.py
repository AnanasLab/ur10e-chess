"""One independent attempt per recorded position using the live detector and planner."""

from trial import *
from view import observe, pair
import cv2

cv2.setNumThreads(3)
link = Link()
with (D / "baseline.jsonl").open("w") as f:
    for i, (b, ref) in enumerate(references()):
        if i == 66:
            break
        move = moves[i]
        r = dict(i=i, san=b.san(move), stage="vision")
        try:
            ims = pair(f"ref{i:02}")
            t = time.monotonic()
            d = observe(ims, ref["stock"])
            r.update(
                vision_s=time.monotonic() - t,
                vision=diff(b, d),
                turn=d["white_turn"] == b.turn,
            )
            if not r["turn"]:
                raise ValueError("wrong side")
            r["stage"] = "position"
            obs = pr.position(d)
            if move not in obs.legal_moves:
                raise ValueError("move illegal on perceived board")
            r["stage"] = "plan"
            t = time.monotonic()
            actions, plans = pr.plan_actions(link, obs, move, d)
            r["plan_s"] = time.monotonic() - t
            r["stage"] = "physics"
            r.update(assess(Sim(ref, b.turn), plans, b, move))
            if r["ok"]:
                r["stage"] = "placed"
        except Exception as ex:
            r["error"] = str(ex)
        print(dump(r), file=f, flush=True)
