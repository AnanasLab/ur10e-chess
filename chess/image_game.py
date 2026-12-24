"""Recompute the demonstration from PNGs alone. No game log, PGN or trace input."""

import argparse, json, shutil, time
from pathlib import Path
import chess, chess.engine, cv2
from game import perceive, remember
from players import Player, tasks
from motion import clearance
import numpy as np


def replay(folder, output, follow=False):
    players = [Player(c, chess.STARTING_FEN) for c in (True, False)]
    reserved = []
    rows = []
    with chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish")) as engine:
        while True:
            p = folder / f"view-{len(rows):03}.png"
            if follow:
                while not p.exists():
                    time.sleep(1)
                time.sleep(0.15)
            rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            start = time.perf_counter()
            det, B, C = perceive(rgb, reserved, photo=True)
            active = [p for p in players if p.poll(det)]
            assert len(active) == 1
            player = active[0]
            if player.board.is_game_over():
                break
            move = player.choose(engine, 6 if player.color else 1)
            transfers = []
            for seen, s, dst, z in tasks(player.board, move, det, B, C):
                o = seen[s]
                src = np.array([o["x"], o["y"]])
                lift, _ = clearance(
                    src,
                    dst,
                    o["symbol"].lower(),
                    {k: v for k, v in seen.items() if k != s},
                )
                transfers.append(
                    dict(
                        source=s,
                        center=src.tolist(),
                        destination=dst.tolist(),
                        lift_mm=1000 * lift,
                    )
                )
                remember(reserved, seen, s, dst, z)
            rows.append(
                dict(
                    uci=move.uci(),
                    pressed=det["pressed"],
                    transfers=transfers,
                    decision_s=time.perf_counter() - start,
                )
            )
            player.board.push(move)
            assert not any(p.poll(det) for p in players), (
                "duplicate frame retriggered motion"
            )
            print(len(rows), move, flush=True)
    result = dict(
        result=player.board.result(),
        terminal_fen=player.board.fen(),
        moves=rows,
        duplicates_ignored=len(rows),
    )
    output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--follow", action="store_true")
    a = p.parse_args()
    replay(**vars(a))
