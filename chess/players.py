"""One controller per colour. Only RGB observations and legal history enter here."""

import chess, chess.engine
import numpy as np
from scene import xy, a
import table


def expected(b):
    return {chess.square_name(s): p.symbol() for s, p in b.piece_map().items()}


def symbols(obs):
    return {s: o["symbol"] for s, o in obs.items()}


def diff(x, y):
    return {
        s: (x.get(s), y.get(s)) for s in x.keys() | y.keys() if x.get(s) != y.get(s)
    }


class Player:
    def __init__(self, color, fen):
        self.color = color
        self.last_seen = None
        self.board = chess.Board(fen)

    def poll(self, det):
        if det["pressed"] != ("right" if self.color else "left"):
            return False
        seen = symbols(det["pieces"])
        b = self.board
        if b.turn != self.color:
            if seen == self.last_seen:
                return False  # A duplicate frame from before our own move.
            matches = []
            for m in list(b.legal_moves):
                b.push(m)
                if expected(b) == seen:
                    matches.append(m)
                b.pop()
            if not matches and seen == expected(b):
                return False
            if len(matches) != 1:
                raise ValueError(
                    ("cannot infer opponent move", diff(seen, expected(b)))
                )
            b.push(matches[0])
        if seen != expected(b):
            raise ValueError(("position mismatch", diff(seen, expected(b))))
        self.last_seen = seen
        return True

    def choose(self, engine, depth, token="*"):
        if token != "*":
            return self.board.parse_san(token)
        return engine.play(self.board, chess.engine.Limit(depth=depth)).move


class MissingPromotion(Exception):
    pass


def tasks(board, m, det, B, C):
    s, t = map(chess.square_name, [m.from_square, m.to_square])
    obs = det["pieces"].copy()
    stock = list(det["stock"])
    # A missed detection must never make a previously used spot look free.
    # Reservations are obstacles only. A promotion still needs a fresh sighting.
    reserved = list(det.get("reserved", []))
    for i, o in enumerate(reserved):
        obs["reserved" + str(i)] = o
    actions = []
    for i, o in enumerate(stock):
        obs["table" + str(i)] = o

    def move(src, key, pos, z):
        actions.append((obs.copy(), src, np.array(pos), z))
        o = obs.pop(src)
        obs[key] = dict(o, x=pos[0], y=pos[1], z=z)

    def park(src):
        o = obs[src]
        pos = table.parking(B, C, stock + reserved, o["symbol"], [o["x"], o["y"]], det.get("excluded", ()), placement_views=det.get("placement_views"))
        key = "new" + str(len(stock))
        move(src, key, pos, -a.THICKNESS)
        stock.append(obs[key])

    if board.is_capture(m):
        park(t if not board.is_en_passant(m) else t[0] + s[1])
    if m.promotion:
        sym = chess.Piece(m.promotion, board.turn).symbol()
        found = [
            key
            for key, o in obs.items()
            if key.startswith("table") and o["symbol"] == sym
        ]
        if not found:
            raise MissingPromotion(
                "No captured "
                + sym
                + " visible. Move skipped before touching the board."
            )
        park(s)
        move(found[0], t, xy(t), 0.0)
    elif board.is_castling(m):
        short = t[0] == "g"
        rook = ("f" if short else "d") + s[1]
        corner = ("h" if short else "a") + s[1]
        landing = xy(t).copy()
        if short:
            # The king must clear the rook both before and after the rook moves.
            # Split any inward displacement between the two gaps, keeping the
            # whole king base inside its square. Both paths still undergo audit.
            from envelopes import RADIUS
            room = max(0., a.PITCH[0] / 2 - RADIUS["k"])
            inward = min(0., obs[corner]["x"] - xy(corner)[0])
            landing[0] += max(-room, inward / 2)
        move(s, t, landing, 0.0)
        move(corner, rook, xy(rook), 0.0)
    else:
        move(s, t, xy(t), 0.0)
    return actions


def wait_for_turn(player, frames):
    """Consume camera detections until this colour is on the clock.

    frames can be a live stream or an offline replay. The caller pushes its
    own move only after placement and a successful press. No motor I/O here.
    """
    for detection in frames:
        if player.poll(detection):
            return detection
    return None
