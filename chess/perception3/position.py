"""Infer one legal transition without supplying a PGN move to perception."""

import numpy as np, chess
from data import SYMS


def raw(board):
    return {chess.square_name(s): p.symbol() for s, p in board.piece_map().items()}


def resolve(d, previous, after_move=False):
    out, reason = _resolve(d, previous)
    if out is not None or "other_piece_view" not in d:
        return out, reason
    alt=d["other_piece_view"]
    out, why=_resolve({**d,**alt},previous)
    if out is not None:
        d.update(alt)
        d["selected_piece_view"]="multiview"
    return out, why if out is not None else str(reason)+" / "+str(why)


def _resolve(d, previous):
    if d.get("duplicates"):
        return None, "duplicate observations at " + ",".join(d["duplicates"])
    if "white_turn" not in d:
        return None, d.get("clock_error", "clock_unknown")
    candidates = [previous.copy()]
    for m in previous.legal_moves:
        q = previous.copy()
        q.push(m)
        candidates.append(q)
    exact = {s: o.get("symbol") for s, o in d["pieces"].items()}
    same = [b for b in candidates if b.turn == d["white_turn"] and raw(b) == exact]
    if len(same) == 1:
        return same[0], None
    scores = []
    for b in candidates:
        if b.turn != d["white_turn"]:
            continue
        ex = raw(b)
        # A visible extra or missing object can be an actual execution failure.
        # Never infer a physical XY coordinate from the game history.
        if set(ex) != set(d["pieces"]):
            continue
        log = 0.0
        for sq, sym in ex.items():
            obj = d["pieces"][sq]
            prob = obj["probs"][SYMS.index(sym)]
            log += np.log(max(prob, 1e-9))
        # Unchanged squares have the same likelihood under every legal candidate.
        # Their individual classification errors cannot distinguish two moves.
        scores.append((log, b))
    scores.sort(key=lambda s: -s[0])
    if not scores:
        return None, "physical arrangement conflicts with the journal"
    if len(scores) > 1 and scores[0][0] - scores[1][0] < np.log(3):
        return None, "ambiguous legal transition"
    return scores[0][1], None


def initial(d):
    if d.get("duplicates"):
        raise ValueError("duplicate observations at " + ",".join(d["duplicates"]))
    b = chess.Board.empty()
    for sq, o in d["pieces"].items():
        b.set_piece_at(chess.parse_square(sq), chess.Piece.from_symbol(o["symbol"]))
    b.turn = d.get("white_turn", d.get("pressed") == "right")
    b.castling_rights = b.rooks & chess.BB_CORNERS
    b.castling_rights = b.clean_castling_rights()
    if not b.is_valid():
        raise ValueError("Позиция не распознана однозначно")
    return b
