"""Replay real wrist/shoulder RGB through the two previous estimators and the new journal."""

from pathlib import Path
import argparse, json, sys, time
import cv2, chess
from evaluate import records
from data import P

sys.path.insert(0, str(P / "match11"))
from view import observe
from legacy_journal import reconcile
from position import raw


def run(out):
    previous = {}
    rows = []
    for session, i, path, expected, _ in records():
        journal = previous.setdefault(session, chess.Board())
        ims = [
            cv2.imread(str(path.with_name(path.stem + f"-{k}.jpg")))[:, :, ::-1].copy()
            for k in range(2)
        ]
        row = dict(session=session, capture=path.stem)
        t = time.monotonic()
        try:
            scene = observe(ims)
            d, b, method = reconcile(ims, scene, journal)
            a = raw(b)
            ref = raw(expected)
            row.update(
                wrong={
                    s: [ref.get(s), a.get(s)]
                    for s in sorted(set(ref) | set(a))
                    if a.get(s) != ref.get(s)
                },
                clock_ok=bool(expected.turn == d["white_turn"]),
                method=method,
            )
            previous[session] = b
        except (ValueError, RuntimeError, cv2.error) as e:
            row["error"] = str(e)
        row["seconds"] = time.monotonic() - t
        rows.append(row)
        out.write_text(
            json.dumps(
                dict(
                    mode="legacy-journal",
                    reference="PGN + archived move count and repeated observations at final ply. No independently surveyed positions.",
                    rows=rows,
                ),
                indent=2,
            )
        )
    print(
        len(rows),
        "captures",
        sum("error" in r for r in rows),
        "unresolved",
        sum(r.get("wrong") == {} and r.get("clock_ok") for r in rows if "wrong" in r),
        "position and turn correct",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
