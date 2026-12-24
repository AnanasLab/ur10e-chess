from functools import lru_cache
import sys, json, cv2, numpy as np, chess
import vision as v, refine, game, real_clock, table, stock_refine
from scene import HERE, L, a

sys.path.insert(0, str(HERE / "variable" / "v2"))
import locate_board as board_finder

cams = json.loads((HERE / "live/cameras.json").read_text())


def clock(pair):
    return real_clock.measure(*pair, cams, L["clock"])


def find_grid(flat, camera):
    """Match physical edges, checker intersections and printed coordinates."""
    K, D = np.asarray(camera["K"]), np.asarray(camera["D"])
    with np.errstate(all="ignore"):
        score, board = board_finder.localize(flat)
    if not np.isfinite(score) or score <= 0:
        raise ValueError("Не удалось определить ориентацию доски по обозначениям")
    # Return to the original lens coordinates for piece crops and stereo fitting.
    xy = board_finder.corners
    world = board_finder.apply(board, np.c_[xy, np.zeros(4)])
    T = np.linalg.inv(camera["T"])
    return cv2.projectPoints(world, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, D)[0][:, 0].tolist()


@lru_cache(None)
def knight_net():
    return cv2.dnn.readNetFromONNX(str(HERE / "variable/v2/video.onnx"))


def fit_knights(flat, board, pieces, alternatives):
    # The network averages direction vectors from four rotated views.
    # Their length measures agreement. Blend on the circle, including at ±pi.
    if not pieces:
        return
    z = board_finder.logits(flat, board, knight_net())
    for square, o in pieces.items():
        # Replay may resolve a disputed type from history. Keep its knight
        # alternative in the same frame and with the same pose estimate.
        contour = alternatives[square]["N" if o["symbol"].isupper() else "n"]
        i = v.NAMES.index(square)
        direction = z[i, 15:17].astype(float)
        weight = min(1.0, np.linalg.norm(direction))
        angle = contour["yaw"]
        direction += (1 - weight) * np.array([np.cos(angle), np.sin(angle)])
        xy = board_finder.XY[i] + 0.005 * z[i, 13:15]
        base = o if o["symbol"].lower() == "n" else contour
        xy = weight * xy + (1 - weight) * np.array([base["x"], base["y"]])
        pose = dict(x=float(xy[0]), y=float(xy[1]),
                    yaw=float(np.arctan2(direction[1], direction[0])))
        contour.update(pose)
        if o["symbol"].lower() == "n":
            o.update(pose)


def observe(pair, reserved=(), measurement=None):
    im, shoulder = pair
    m = measurement if measurement is not None else clock(pair)
    if m["pressed"] == "unknown":
        raise ValueError("Не видно однозначного положения клавиши")
    c = cams["wrist"]
    K = np.array(c["K"])
    D = np.array(c["D"])
    cal = json.loads((HERE / "vision_cal.json").read_text())
    flat = cv2.undistort(im, K, D)
    cal["board"] = find_grid(flat, c)
    patches = v.patches(im, cal)
    chips, _, corners = patches
    raw = v.detect_yolo(im, cal, prepared=patches)
    game.L["camera"] = c
    B = game.register(cv2.undistortPoints(np.float64(corners), K, D, P=K)[:, 0], True)
    refine.L["board"] = B.tolist()
    # Cache silhouettes at millimetre resolution in the current board frame.
    eye = (np.linalg.inv(B) @ np.asarray(c["T"]))[:3, 3] * 1000
    alternatives = {}
    det = refine.refine(
        chips,
        raw,
        alternatives=alternatives,
        eye=tuple(np.rint(eye)),
        shoulder=shoulder,
        camera=cams["shoulder_down"],
        distorted=True,
    )
    fit_knights(flat, B, det["pieces"], alternatives)
    P = np.array(m["corners_world"])
    N = B[:3, 2]
    X = P[:2].mean(0) - P[2:].mean(0)
    X -= N * (X @ N)
    X /= np.linalg.norm(X)
    C = np.eye(4)
    C[:3, :3] = np.c_[X, np.cross(N, X), N]
    C[:3, 3] = P.mean(0) - C[:3, :3] @ [0, 0.024, 0.048]
    table.T = np.array(c["T"])
    pin = np.array([[table.F, 0, 639.5], [0, table.F, 359.5], [0, 0, 1.0]])
    canonical = cv2.undistort(im, K, D, None, pin)
    stock = table.identify(canonical, B, C)
    if reserved:
        stock = stock_refine.identify(canonical, B, C, reserved) + [
            o
            for o in stock
            if all(np.hypot(o["x"] - z["x"], o["y"] - z["y"]) > 0.022 for z in reserved)
        ]
    return dict(
        pieces=det["pieces"],
        alternatives=alternatives,
        eye=tuple(np.rint(eye)),
        stock=stock,
        reserved=list(reserved),
        pressed=m["pressed"],
        clock=m,
        B=B,
        C=C,
        white_turn=real_clock.white_to_move(m),
        point=real_clock.pad_target(m, C, real_clock.near_pad(m)),
    )


def position(d):
    b = chess.Board.empty()
    for sq, o in d["pieces"].items():
        b.set_piece_at(chess.parse_square(sq), chess.Piece.from_symbol(o["symbol"]))
    b.turn = d.get("white_turn", d["pressed"] == "right")
    b.castling_rights = b.rooks & chess.BB_CORNERS
    b.castling_rights = b.clean_castling_rights()
    if not b.is_valid():
        raise ValueError("Позиция не распознана однозначно")
    return b
