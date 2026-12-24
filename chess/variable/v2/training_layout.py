"""Place the clock beside the board with its display facing the players."""

import numpy as np
from bounds import collision, plane, sample_clock


def place_scene(scene, board, rng):
    original = np.asarray(scene["T_world_board"])
    for attempt in range(5000):
        clock = sample_clock(board, rng)
        issue = collision(board, clock)
        if issue is None:
            move = board @ np.linalg.inv(original)
            scene.update(T_world_board=board.tolist(), T_world_clock=clock.tolist())
            for piece in scene["pieces"]:
                piece["T"] = (move @ piece["T"]).tolist()
            return
        if issue.startswith("board/") or attempt % 8 == 7:
            angle = rng.uniform(-np.pi, np.pi)
            c, s = np.cos(angle), np.sin(angle)
            board = plane @ np.array([
                [c, -s, 0, rng.uniform(-0.33, 0.24)],
                [s, c, 0, rng.uniform(-0.071, 0.035)],
                [0, 0, 1, 0.030],
                [0, 0, 0, 1],
            ])
    raise RuntimeError("No valid board and clock placement")
