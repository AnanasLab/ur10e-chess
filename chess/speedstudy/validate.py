"""Re-integrate each move, verify the trace and check measured end positions."""

from combined import Combined
from verify import Review
from trial import *
import tracking, time

S = Path(__file__).resolve().parent
name = sys.argv[1]
cls = Combined if name in ("latchCombined", "latchFast") else Review
sim = cls(dict(pieces=initial(), stock=[]), True)
sim.carry = False
home = sim.q.copy()
b = chess.Board()
for i, move in enumerate(moves):
    while True:
        active = S / (name + ".partial")
        rows = (
            (active if active.exists() else S / (name + ".jsonl"))
            .read_text()
            .splitlines()
        )
        if len(rows) > i:
            break
        if not active.exists():
            sys.exit("incomplete")
        time.sleep(2)
    ref = json.loads(rows[i])
    assert ref["i"] == i and ref["ok"] and ref["turn"] and not ref["vision"]
    tag = f"{name}{i:02}"
    plans = json.loads((W / (tag + ".plan")).read_text())
    sim.grips = []
    r = assess(sim, plans, b, move)
    assert r["ok"] and r["pieces"] == ref["pieces"] and sim.grips == ref["grips"]
    assert np.allclose(np.load(W / (tag + ".npy")), sim.trace, rtol=0, atol=1e-10)
    moved = [chess.square_name(move.to_square)]
    if b.is_castling(move):
        moved.append(("f" if b.is_kingside_castling(move) else "d") + moved[0][1])
    err = [
        1000 * np.linalg.norm(xy(s) - [r["pieces"][s]["x"], r["pieces"][s]["y"]])
        for s in moved
    ]
    b.push(move)
    assert len(r["stock"]) == 32 - len(b.piece_map())
    check = tracking.check(name, i, sim.m, mj.MjData(sim.m), sim.r.q)
    # tracking.check writes qpos. Use a separate data instance to avoid disturbing integration.
    print(dump(dict(**check, placement=err, home=max(abs(sim.q - home)))), flush=True)
