import json, cv2, numpy as np, chess
import vision as v, refine, game, locate, real_clock, table, stock_refine
from scene import HERE, L, a

cams = json.loads((HERE / "live/cameras.json").read_text())


def clock(pair):
    return real_clock.measure(*pair, cams, L["clock"])


def observe(pair, reserved=(), measurement=None):
    im, shoulder = pair
    m = measurement if measurement is not None else clock(pair)
    if m["pressed"] == "unknown":
        raise ValueError("Не видно однозначного положения клавиши")
    cal = locate.initial(im)
    for seed in [
        [[551, 439], [846, 481], [892, 183], [593, 140]],
        json.loads((HERE / "vision_cal.json").read_text())["board"],
        cal["board"],
    ]:
        cal["board"] = seed
        try:
            chips, _, corners = v.patches(im, cal)
            # Check all four wooden edges. An intersection fit can be off
            # by a whole square in each direction and still have low residuals.
            H = cv2.getPerspectiveTransform(v.CORNERS, np.float32(corners))

            def wood(x, y):
                pts = v.project(H, np.c_[x, y]).round().astype(int)
                rgb = im[pts[:, 1], pts[:, 0]].astype(float)
                return np.median(rgb[:, 0] - rgb[:, 2])

            u = np.linspace(42, 470, 40)
            scores = []
            for sign in (-1, 1):
                inside = np.full_like(u, 256 + sign * 289)
                outside = np.full_like(u, 256 + sign * 335)
                scores.extend(
                    [
                        wood(inside, u) - wood(outside, u),
                        wood(u, inside) - wood(u, outside),
                    ]
                )
            if min(scores) < 12:
                continue
            break
        except ValueError:
            continue
    else:
        raise ValueError("Не видна сетка доски")

    c = cams["wrist"]
    K = np.array(c["K"])
    D = np.array(c["D"])
    game.L["camera"] = c
    B = game.register(cv2.undistortPoints(np.float64(corners), K, D, P=K)[:, 0], True)
    refine.L["board"] = B.tolist()
    alternatives = {}
    det = {"pieces": {}}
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
        stock=stock,
        reserved=list(reserved),
        pressed=m["pressed"],
        clock=m,
        B=B,
        C=C,
        white_turn=real_clock.white_to_move(m),
        point=P.mean(0) + (-0.028 if real_clock.near_pad(m) == "left" else 0.028) * X,
    )
