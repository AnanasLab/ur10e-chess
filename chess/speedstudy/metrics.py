from common import *
import csv

S = Path(__file__).resolve().parent


def read(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def records(name):
    p = (D if name == "latchCross" else S) / name
    return read(
        p.with_suffix(".partial")
        if p.with_suffix(".partial").exists()
        else p.with_suffix(".jsonl")
    )


def phases(name, r):
    plans = json.loads((W / f"{name}{r['i']:02}.plan").read_text())
    pre = 192 if not r["i"] else 218
    joined = {k: save for k, delay, save in r.get("joined", [])}
    seq = [("Зрение", r["vision_s"]), ("План", r["plan_s"])]
    labels = dict(
        lower="Подход",
        place="Перенос",
        withdraw="Отвод",
        high="К часам",
        home="Возврат",
    )

    def jaw(target, key=""):
        nonlocal pre
        if target != pre:
            t = 1.10 - joined.get(key, 0)
            if t > 1e-6:
                seq.append(("Губки", t))
            pre = target

    for n, p in enumerate(plans):
        j = p["job"]
        for e in p["edges"]:
            k = e["phase"]
            if k == "lower":
                jaw(j["open"], "approach" if n == 0 else "")
            if k == "press":
                seq.append(("Нажатие", 0))
                continue
            seq.append((labels[k], len(np.arange(0, e["seconds"], 0.002)) * 0.002))
            if k == "lower":
                jaw(j["close"])
            if k == "place":
                jaw(j["open"])
            if k == "high":
                jaw(218, "clock")
    ix = seq.index(("Нажатие", 0))
    press = r["sim_s"] - sum(t for _, t in seq[2:])
    assert 0.1 < press < 4, (name, r["i"], press)
    seq[ix] = ("Нажатие", press)
    return seq


def rows(name):
    src = records(name)
    ver = read(
        D / "verified.jsonl" if name == "latchCross" else S / (name + "-check.jsonl")
    )
    b = chess.Board()
    for i, (r, v) in enumerate(zip(src, ver)):
        assert i == r["i"] == v["i"] and r["ok"]
        m = moves[i]
        kind = (
            "castle"
            if b.is_castling(m)
            else "capture" if b.is_capture(m) else "ordinary"
        )
        b.push(m)
        seq = phases(name, r)
        row = dict(
            run=name,
            ply=i + 1,
            move=str(i // 2 + 1) + ("…" if i % 2 else ".") + r["san"],
            kind=kind,
            total=sum(t for _, t in seq),
            motion=r["sim_s"],
            peak_N=r["peak_N"],
            max_mm=max(v.get("placement", v.get("placement_mm"))),
            rejected=len(r["rejections"]),
        )
        for key in [
            "Зрение",
            "План",
            "Подход",
            "Перенос",
            "Отвод",
            "К часам",
            "Нажатие",
            "Возврат",
            "Губки",
        ]:
            row[key] = sum(t for k, t in seq if k == key)
        yield row


if __name__ == "__main__":
    data = [r for name in ["latchCross", "latchFast"] for r in rows(name)]
    with (S / "moves.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        for r in data:
            w.writerow(
                {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}
            )
