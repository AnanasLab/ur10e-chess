"""Simulated chess. Only observe() supplies measurements to the policy."""

import argparse, shutil, time, contextlib, hashlib
import chess.engine, chess.pgn
from motion import *
from players import *

LINES = {
    "mate": "f3 * g4 *",
    "scholar": "e4 e5 Qh5 Nc6 Bc4 Nf6 Qxf7#",
    "budapest": "d4 Nf6 c4 e5 dxe5 Ng4 Bf4 Nc6 Nf3 Bb4+ Nbd2 Qe7 a3 Ngxe5 axb4 Nd3#",
    "castle": "e4 e5 Nf3 Nc6 Bc4 Nf6 O-O",
    "selfplay": "",
}


def require(test, reason):
    if not test:
        raise RuntimeError(str(reason))


def register(corners, photo=False):
    # Intersect calibrated camera rays with the known support plane, fit rigid axes.
    T = np.array(L["camera"]["T"])
    f = 360 / np.tan(np.deg2rad(57.9 / 2))
    K = (
        np.array(L["camera"]["K"])
        if photo
        else np.array([[f, 0, 639.5], [0, f, 359.5], [0, 0, 1]])
    )
    rays = np.c_[corners, np.ones(4)] @ np.linalg.inv(K).T @ T[:3, :3].T
    p = (
        T[:3, 3]
        + rays
        * ((np.array(L["table"]) + a.THICKNESS * N - T[:3, 3]) @ N / (rays @ N))[
            :, None
        ]
    )
    x = p[1] + p[2] - p[0] - p[3] + np.cross(p[2] + p[3] - p[0] - p[1], N)
    x /= np.linalg.norm(x)
    t = np.eye(4)
    t[:3, :3] = np.stack([x, np.cross(N, x), N], 1)
    t[:3, 3] = p.mean(0)
    return t


def audit_transfer(r, start, events, s, dst, z):
    tr = np.asarray(r.trace[start:])
    ev = r.events[events:]
    # Identify moved body from its pre-move position only for scoring.
    adr = np.array([r.m.jnt_qposadr[r.m.body_jntadr[i]] for i in r.ids])
    pts = (tr[:, adr[:, None] + np.arange(3)] - B[:3, 3]) @ B[:3, :3]
    i = np.linalg.norm(pts[0, :, :2] - s, axis=1).argmin()
    name = list(r.p)[i]
    other = np.delete(pts - pts[0], i, axis=1)
    err = np.linalg.norm(pts[-1, i, :2] - dst) * 1000
    drift = np.max(np.linalg.norm(other, axis=2)) * 1000 if other.size else 0
    peak = pts[:, i, 2].max() * 1000
    unexpected = [
        (u, v)
        for e in ev
        for u, v in e["contacts"]
        if u not in arm.PAD_NAMES or not v.startswith(name + "_c")
    ]
    carry = next(e for e in ev if e["phase"] == "carry")
    both = set(u for u, v in carry["contacts"]) == set(arm.PAD_NAMES)
    release = next(e for e in ev if e["phase"] == "release")
    j = min(len(tr) - 1, max(0, round(release["start"] / 0.020) - start - 1))
    info = dict(
        body=name,
        landing_mm=err,
        other_drift_mm=drift,
        peak_mm=peak,
        pre_release_mm=(pts[j, i, 2] - z) * 1000,
        both_pads=both,
        unexpected=unexpected,
    )
    require(
        both
        and peak > 5
        and err < min(a.PITCH) * 500
        and abs(pts[-1, i, 2] - z) < 0.002
        and not unexpected
        and drift < 2,
        info,
    )
    return info


def stock_truth(r):
    out = []
    for i, k in zip(r.ids, r.syms):
        x, y, z = B[:3, :3].T @ (r.d.xpos[i] - B[:3, 3])
        if z < -0.015:
            R = B[:3, :3].T @ r.d.xmat[i].reshape(3, 3)
            out.append(dict(symbol=k, x=x, y=y, z=z, yaw=np.arctan2(R[1, 0], R[0, 0])))
    return out


def perceive(
    rgb, reserved, *, photo, verify=True, mode="yolo", weights=HERE, refine_stock=True
):
    """Policy input is one calibrated RGB image plus the prior parking requests."""
    import vision
    from locate import initial

    cal = initial(rgb)
    det = (
        vision.detect(rgb, cal)
        if mode == "grid"
        else vision.detect_yolo(
            rgb, cal, detail=(weights / "vision_detail.onnx").exists()
        )
    )
    det["yolo_labels"] = {
        s: o.get("yolo_symbol", o["symbol"]) for s, o in det["pieces"].items()
    }
    board_pose = register(det["corners"])
    clock_pose = table.clock_pose(rgb, board_pose)
    if verify:
        import templates

        det["raw"] = symbols(det["pieces"])
        templates.verify(rgb, det, board_pose, photo)
    det["stock"] = table.identify(rgb, board_pose, clock_pose)
    if refine_stock and reserved:
        import stock_refine

        # Keep independently detected objects beyond the remembered
        # sites, e.g. an opponent's captures placed elsewhere.
        fresh = stock_refine.identify(rgb, board_pose, clock_pose, reserved)
        fresh.extend(
            o
            for o in det["stock"]
            if all(np.hypot(o["x"] - v["x"], o["y"] - v["y"]) > 0.022 for v in reserved)
        )
        det["stock"] = fresh
    det["board_pose"] = board_pose.tolist()
    det["clock_pose"] = clock_pose.tolist()
    det["reserved"] = reserved.copy()
    return det, board_pose, clock_pose


def remember(reserved, seen, s, dst, z):
    if z < 0:
        reserved.append(dict(symbol=seen[s]["symbol"], x=dst[0], y=dst[1], z=z))
    elif s.startswith("table") and reserved:
        distances = [
            np.hypot(o["x"] - seen[s]["x"], o["y"] - seen[s]["y"]) for o in reserved
        ]
        if min(distances) < 0.02:
            reserved.pop(int(np.argmin(distances)))


def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    b = chess.Board(args.fen)
    r = Run(args.seed, args.fen)
    players = [Player(color, args.fen) for color in (True, False)]
    report = dict(
        photo=args.photo,
        verify=args.verify,
        refine_stock=getattr(args, "refine_stock", False),
        black_depth=args.black_depth,
        mode=args.mode,
        seed=args.seed,
        fen=args.fen,
        line=args.line,
        depth=args.depth,
        moves=[],
        observations=[],
        complete=False,
    )
    weights = Path(args.weights) if args.weights else HERE
    report["weights"] = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in weights.glob("vision_*.onnx")
    }
    if args.weights:
        import vision

        grid = cv2.dnn.readNetFromONNX(str(weights / "vision_grid.onnx"))
        yolo = cv2.dnn.readNetFromONNX(str(weights / "vision_yolo.onnx"))
        vision.nets = lambda: grid
        vision.yolo_net = lambda: yolo
    report["mujoco"] = mj.__version__

    reserved = []

    def dump():
        report.update(events=r.events, peak_joint_rad_s=r.peak, sim_s=r.d.time)
        (out / "run.json").write_text(
            json.dumps(report, indent=2, default=lambda v: v.item())
        )
        np.savez_compressed(out / "trace.npz", q=r.trace, dt=0.020)
        game = chess.pgn.Game.from_board(b)
        for side in ["White", "Black"]:
            sources = {
                row["source"]
                for j, row in enumerate(report["moves"])
                if (j % 2 == 0) == (chess.Board(args.fen).turn == (side == "White"))
            }
            game.headers[side] = "/".join(sorted(sources)) or "?"
        game.headers["Event"] = "Sorbonne simulation"
        (out / "game.pgn").write_text(str(game) + "\n")

    with contextlib.ExitStack() as stack:
        engine = stack.enter_context(
            chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish"))
        )
        report["engine"] = engine.id["name"]
        render = (
            None
            if args.mode == "oracle" or args.photo
            else stack.enter_context(mj.Renderer(r.m, 720, 1280))
        )

        def observe():
            start = time.perf_counter()
            render_s = 0.0
            if args.mode == "oracle":
                det = dict(
                    pieces=r.truth(),
                    stock=stock_truth(r),
                    pressed="right" if r.d.joint("clock_tilt").qpos[0] > 0 else "left",
                )
            else:
                import vision

                if args.photo:
                    import photo, photo_bank

                    rgb = photo_bank.canonical(photo.render(r.m, r.d, r.p))
                else:
                    rgb = snap(render, r.d)
                render_s = time.perf_counter() - start
                save(out / f"view-{b.ply():03}.png", rgb)
                start = time.perf_counter()
                det, r.B, r.C = perceive(
                    rgb,
                    reserved,
                    photo=args.photo,
                    verify=args.verify,
                    mode=args.mode,
                    weights=weights,
                    refine_stock=report["refine_stock"],
                )
            elapsed = time.perf_counter() - start
            obs = det["pieces"]
            side = det["pressed"]
            truth = r.truth()
            det["reserved"] = reserved.copy()
            record = dict(ply=b.ply(), seconds=elapsed, render_s=render_s, **det)
            report["observations"].append(record)
            require(side == ("right" if b.turn else "left"), ("clock", side, b.turn))
            require(
                not diff(symbols(obs), expected(b)),
                ("image", diff(symbols(obs), expected(b))),
            )
            # Independent ground truth checks never supply corrected coordinates or labels.
            require(
                not diff(symbols(truth), expected(b)),
                ("physics", diff(symbols(truth), expected(b))),
            )
            require(
                all(
                    v["upright"] > 0.99 and abs(v["z"]) < 0.002 for v in truth.values()
                ),
                "fallen piece",
            )
            require((r.d.joint("clock_tilt").qpos[0] > 0) == b.turn, "physical clock")
            record["center_mm"] = {
                s: 1000
                * np.linalg.norm(
                    world(r.B, [o["x"], o["y"], 0])
                    - world(B, [truth[s]["x"], truth[s]["y"], 0])
                )
                for s, o in obs.items()
            }
            # History retains castling rights, en passant and repetition. The image
            # must independently reproduce every square before this position is used.
            active = [p for p in players if p.poll(det)]
            require(len(active) == 1, "waiting for an unambiguous clock edge")
            return det, active[0]

        try:
            det, player = observe()
            for i in range(args.limit):
                if b.is_game_over():
                    break
                tokens = (
                    LINES[args.line].split()
                    if args.moves is None
                    else args.moves.split()
                )
                if i >= len(tokens) and (
                    args.moves is not None or args.line != "selfplay"
                ):
                    break
                token = tokens[i] if i < len(tokens) else "*"
                start = time.perf_counter()
                m = player.choose(
                    engine,
                    args.depth
                    if player.color or not args.black_depth
                    else args.black_depth,
                    token,
                )
                row = dict(
                    san=b.san(m),
                    uci=m.uci(),
                    source="Stockfish" if token == "*" else "script",
                    think_s=time.perf_counter() - start,
                    start=r.d.time,
                    transfers=[],
                )
                report["moves"].append(row)
                print("PLY", row, flush=True)
                for seen, s, dst, z in tasks(player.board, m, det, r.B, r.C):
                    j = len(r.trace)
                    k = len(r.events)
                    tr = r.transfer(seen, s, dst, z)
                    remember(reserved, seen, s, dst, z)
                    row["transfers"].append(tr)
                    tr.update(
                        audit_transfer(
                            r, j, k, np.array([seen[s]["x"], seen[s]["y"]]), dst, z
                        )
                    )
                row["placed_s"] = r.d.time - row["start"]
                k = len(r.events)
                r.clock(player.color)
                r.home()
                contacts = [(u, v) for e in r.events[k:] for u, v in e["contacts"]]
                require(
                    contacts
                    and all(
                        v == "clock_button" and u in arm.PAD_NAMES for u, v in contacts
                    ),
                    ("clock contacts", contacts),
                )
                row["cycle_s"] = r.d.time - row["start"]
                player.board.push(m)
                b.push(m)
                det, player = observe()
                dump()
            report.update(
                complete=b.is_game_over(),
                result=b.result(),
                termination=str(b.outcome().termination) if b.outcome() else None,
            )
            print("RESULT", b.result(), b.ply(), r.d.time)
        except MissingPromotion as e:
            report["skipped"] = str(e)
            report["skipped_move"] = report["moves"].pop()["uci"]
            print(e)
        except Exception as e:
            report["error"] = str(e)
            raise
        finally:
            dump()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights")
    p.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--black-depth", type=int)
    p.add_argument(
        "--refine-stock",
        action="store_true",
        help="Refit known captured pieces to the current RGB silhouettes",
    )
    p.add_argument("--photo", action="store_true")
    p.add_argument("--mode", choices=["grid", "yolo", "oracle"], default="yolo")
    p.add_argument("--line", choices=LINES, default="selfplay")
    p.add_argument("--moves")
    p.add_argument("--fen", default=chess.STARTING_FEN)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--out", required=True)
    main(p.parse_args())
