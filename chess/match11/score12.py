from view import *


def diff(b, d):
    p = players.expected(b)
    q = {s: o["symbol"] for s, o in d["pieces"].items()}
    return {
        s: p.get(s, ".") + q.get(s, ".")
        for s in sorted(set(p) | set(q))
        if p.get(s) != q.get(s)
    }


if __name__ == "__main__":
    cv2.setNumThreads(3)
    with (D / "vision.jsonl").open("w") as f:
        for i, (b, ref) in enumerate(references()):
            tag = f"ref{i:02}"
            if not (W / f"{tag}-shoulder_down.jpg").exists():
                break
            ims = pair(tag)
            r = dict(i=i)
            t = time.monotonic()
            try:
                d = observe(ims, ref["stock"])
                r.update(
                    seconds=time.monotonic() - t,
                    turn=d["white_turn"] == b.turn,
                    live=diff(b, d),
                )
                (W / f"{tag}.json").write_text(dump(d))
                for k in ["metric", "video"]:
                    e = improved(ims, d, k)
                    r[k] = diff(b, e)
                    if k == "metric":
                        (W / f"{tag}-metric.json").write_text(dump(e))
            except Exception as ex:
                r["error"] = str(ex)
            print(dump(r), file=f, flush=True)
