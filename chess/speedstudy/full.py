"""Experimental full replay. Resume by deterministic re-execution from the initial state."""

from continuous import *
import adaptive as search, royals, fast_geometry
from link import Link as Original
from batch_link import Link
from view import side
from combined import Combined as Review

D = Path(__file__).resolve().parent


def run(name, variant):
    cv2.setNumThreads(3)
    link = (Link(), Original())
    camera = Render()
    b = chess.Board()
    reserved = []
    from mechanics import Physical

    sim = (Review if name.startswith("latch") else Sim)(
        dict(pieces=initial(), stock=[]), True
    )
    sim.carry = False
    sim.grips = []
    log = D / (name + ".jsonl")
    prev = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    if prev and "error" in prev[-1]:
        with (D / (name + "-interruptions.jsonl")).open("a") as f:
            print(dump(prev.pop()), file=f)
    with log.with_suffix(".partial").open("w") as f:
        for i, move in enumerate(moves + [None]):
            tag = f"{name}{i:02}"
            r = dict(i=i, san=b.san(move) if move else "end")
            try:
                if i < len(prev):
                    r = prev[i]
                    if move is None:
                        break
                    d = load(W / (tag + ".json"))
                    plans = json.loads((W / (tag + ".plan")).read_text())
                    actions = list(pr.transfers(pr.position(d), move, d))
                    check = assess(sim, plans, b, move)
                    assert check["ok"] and check["pieces"] == r["pieces"]
                else:
                    t = time.monotonic()
                    ims = camera.get(tag, sim)
                    r["render_s"] = time.monotonic() - t
                    t = time.monotonic()
                    d = side(fast_geometry.observe(ims, reserved))

                    d = (
                        royals.measured(ims, d)
                        if variant == "stereo"
                        else improved(ims, d, variant)
                    )
                    r.update(
                        vision_s=time.monotonic() - t,
                        vision=diff(b, d),
                        turn=d["white_turn"] == b.turn,
                    )
                    (W / (tag + ".json")).write_text(dump(d))
                    if not r["turn"]:
                        raise ValueError("clock turn")
                    observed = pr.position(d)
                    if move is None:
                        break
                    if move not in observed.legal_moves:
                        raise ValueError("recorded move illegal on perceived board")
                    t = time.monotonic()
                    actions, plans = search.plan(link, observed, move, d, r)
                    r["plan_s"] = time.monotonic() - t
                    (W / (tag + ".plan")).write_text(dump(plans))
                    sim.grips = []
                    r.update(assess(sim, plans, b, move))
                    r["grips"] = sim.grips
                    r["joined"] = sim.joined
                    np.save(W / (tag + ".npy"), sim.trace)
                    if not r["ok"]:
                        raise ValueError("physical result differs")
                for _, seen, s, dst, z in actions:
                    history.remember(reserved, seen, s, dst, z)
                b.push(move)
            except Exception as ex:
                r["error"] = str(ex)
                traceback.print_exc()
                break
            finally:
                print(dump(r), file=f, flush=True)
                print(dump({k: v for k, v in r.items() if k != "pieces"}), flush=True)
    log.with_suffix(".partial").replace(log)


if __name__ == "__main__":
    run(*sys.argv[1:])
