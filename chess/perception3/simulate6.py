"""Offline PGN replay. Perception receives RGB/calibration only; physics is the evaluator."""

from pathlib import Path
import os, sys, argparse, json, time, shutil, tempfile, importlib.util
import cv2, numpy as np, chess.pgn
from scenes import ROOT, cams
from data import project
from position import resolve, raw

sys.path.insert(0, str(ROOT / "match11"))
import common
from mechanics import Physical
from trial import assess
import play_real as pr
import active
from turn_view import search, knight_measurement


class Planner:
    """Load only the offline planner and its calibration. No station or motion driver."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        for f in ("home.json", "pre.json", "world.json"):
            shutil.copy2(ROOT / "live" / f, d / f)
        f = d / "planner.py"
        shutil.copy2(ROOT / "match11/g11planner.py", f)
        sys.path.insert(0, str(ROOT / "live"))
        spec = importlib.util.spec_from_file_location("chess_offline", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.p = mod.Plan()
        self.last = None
        self.start_q = None
        self.reasons = {}
        from placements import options
        self.grasp_options=options

    def on_rejection(self, job, exc):
        msg=str(exc)
        self.reasons[msg]=self.reasons.get(msg,0)+1
        if self.reasons[msg]==1:
            print("plan candidate rejected",job.get("kind"),job.get("axis_deg"),msg,flush=True)

    def request(self, op, **kw):
        if op != "plan":
            raise ValueError(op)
        try:
            self.last = self.p.make(
                kw["job"], self.last if kw.get("append") else None, start_q=self.start_q
            )
        except ValueError as e:
            raise pr.PlanRejected(str(e)) from e
        return dict(plan=self.last)


class Cameras:
    def __init__(self, run, blender, gpu, cache=None):
        self.run = run
        self.blender = blender
        self.gpu = gpu
        self.cache = cache
        self.pool = None

    def close(self):
        if self.pool is not None:
            self.pool.close()

    def observe(self, sim, ply, tag="", names=None, home=None):
        jobs = []
        views = []
        poses, delta = (
            active.camposes(sim, home)
            if home
            else ({n: np.array(c["T"]) for n, c in cams.items()}, {})
        )
        link_world = {k: v.tolist() for k, v in active.transforms(sim).items()}
        for name, c in cams.items():
            if names is not None and name not in names:
                continue
            path = self.run / f"{ply:02}{tag}-{name}.jpg"
            cal = dict(
                K=c["K"], size=c["size"], camera=name, T_world_cam=poses[name].tolist()
            )
            jobs.append(
                dict(
                    **cal,
                    scene=ply,
                    view=name,
                    T_world_wrist=poses["wrist"].tolist(),
                    link_delta={k: v.tolist() for k, v in delta.items()},
                    link_world=link_world,
                    output=str(path),
                    T_world_board=common.B.tolist(),
                    T_world_clock=common.C.tolist(),
                    tilt=float(sim.tilt[0]),
                    pieces=[
                        dict(symbol=r["symbol"], T=r["T"].tolist()) for r in sim.items()
                    ],
                )
            )
            views.append((cal, path))
        jobsfile = self.run / f"{ply:02}{tag}.jobs"
        jobsfile.write_text("".join(json.dumps(j) + "\n" for j in jobs))
        if self.cache:
            cached = self.cache / jobsfile.name
            if cached.exists():
                old = [json.loads(line) for line in cached.read_text().splitlines()]
                paths = [Path(j["output"]) for j in old]

                def signature(j):
                    return {k: v for k, v in j.items() if k != "output"}

                if list(map(signature, jobs)) == list(map(signature, old)) and all(
                    p.exists() for p in paths
                ):
                    return [
                        (c, cv2.imread(str(p))[:, :, ::-1].copy())
                        for (c, _), p in zip(views, paths)
                    ]
        from host_render import request as host_render
        if self.gpu == "--gpu" and host_render(jobsfile):
            return [(cal, cv2.imread(str(p))[:, :, ::-1].copy()) for cal, p in views]
        if self.pool is None:
            from native_renderer import RenderPool, camera_workers, free_mib
            self.pool = RenderPool(self.blender, self.gpu, self.run / "render-workers",
                                   1 if self.gpu == "--metal" else camera_workers(free_mib()))
        self.pool.render(jobs)
        return [(cal, cv2.imread(str(p))[:, :, ::-1].copy()) for cal, p in views]


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pgn = ROOT / f"match{args.game}/game.pgn"
    with pgn.open() as source:
        game = chess.pgn.read_game(source)
    if game is None or game.errors or game.headers["Round"] != str(args.game):
        raise ValueError(f"Invalid game {args.game} in {pgn}")
    moves = list(game.mainline_moves())
    if len(moves) != {6: 50, 11: 136, 12: 66}[args.game] or game.board() != chess.Board():
        raise ValueError(f"Incomplete replay in {pgn}")
    init = common.initial()
    sim = Physical(dict(pieces=init, stock=[]), True)
    import mujoco

    mujoco.mj_forward(sim.m, sim.d)
    camera = Cameras(
        out, args.blender, "--metal" if args.metal else "--gpu", args.render_cache
    )
    model = None
    if args.mode == "trained":
        from engine import Engine

        model = Engine(
            args.weights / "A/checkpoint_best_total.pth", args.weights / "B.pt",
            mask_dedup=not args.no_mask_dedup,
        )
        print(f"game {args.game}: mask_dedup={model.mask_dedup}", flush=True)
    home = active.transforms(sim)
    link = Planner() if args.mode != "render-start" else None
    journal = chess.Board()
    prev = journal.copy()
    report = dict(game=args.game, expected=len(moves), mode=args.mode, completed=0,
                  plies=[], arm_render="calibrated_link_poses")
    if model is not None:
        import hashlib
        def digest(p):
            h=hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda:f.read(1048576),b""):h.update(chunk)
            return h.hexdigest()
        report.update(weights=str(args.weights),class_fusion=model.class_fusion,mask_dedup=model.mask_dedup,
                      checkpoint_sha256={k:digest(args.weights/p) for k,p in [('A','A/checkpoint_best_total.pth'),('B','B.pt')]},
                      mujoco=mujoco.__version__,pgn_sha256=digest(pgn))
    status = out / "result.json"
    try:
        for i in range(len(moves) + 1):
            turn_start = t = time.monotonic()
            physics_start = sim.d.time
            frames = camera.observe(sim, i, home=home if model is not None else None)
            row = dict(ply=i + 1, render_s=time.monotonic() - t)
            report["plies"].append(row)
            if args.mode == "render-start":
                break
            t = time.monotonic()
            if model is not None:
                B, turn_clock, _ = search(model, frames)
                T = active.camposes(sim, home)[0]["wrist"]
                aligned = active.overview(sim, B, T)
                row["active_overview"] = aligned
                if aligned:
                    frames = camera.observe(sim, i, "-aligned", home=home)

                def read_scene(frames):
                    try:
                        detected = model.observe(frames,turn_clock=turn_clock)
                        game, why = resolve(detected, prev)
                        return detected, game, why
                    except (ValueError, cv2.error) as e:
                        return None, None, str(e)

                d, observed, why = read_scene(frames)
                if observed is None:
                    row["additional_view_reason"] = why
                    T = active.camposes(sim, home)[0]["wrist"]
                    if active.alternate(sim, B, T):
                        frames = camera.observe(sim, i, "-alternate", home=home)
                        d, observed, why = read_scene(frames)
                if observed is None:
                    raise ValueError(why)
                print("observed", i, d.get("selected_piece_view"), d.get("clock_method"), flush=True)
                row["inference_s"] = d.get("timings_s", {})
                row["raw_wrong"] = sorted(
                    s
                    for s in set(raw(journal)) | set(d["pieces"])
                    if d["pieces"].get(s, {}).get("symbol") != raw(journal).get(s)
                )
                if (
                    observed.board_fen() != journal.board_fen()
                    or observed.turn != journal.turn
                ):
                    raise ValueError(
                        "observed position disagrees with completed physical move"
                    )
                for s, p in d["pieces"].items():
                    p["symbol"] = raw(observed)[s]
            else:
                # Baseline only. Old nets expect raw distorted RGB, not rectified renders.
                from view import observe, improved
                from geometry_baseline import distort

                images = dict(
                    (c["camera"], distort(im, cams[c["camera"]])) for c, im in frames
                )
                ims = [images[k] for k in ["wrist", "shoulder_down"]]
                old = observe(ims)
                if args.mode == "legacy-journal":
                    from legacy_journal import reconcile

                    d, observed, row["recognizer"] = reconcile(ims, old, prev)
                else:
                    d = improved(ims, old, "metric")
                    observed = pr.position(d)
                if (
                    observed.board_fen() != journal.board_fen()
                    or observed.turn != journal.turn
                ):
                    row["wrong_visual"] = {
                        s: [raw(journal).get(s), raw(observed).get(s)]
                        for s in set(raw(journal)) | set(raw(observed))
                        if raw(journal).get(s) != raw(observed).get(s)
                    }
                    raise ValueError("legacy perception disagrees with position")
                if args.mode == "legacy":
                    observed = journal.copy()
            row["perception_s"] = time.monotonic() - t
            if i == len(moves):
                report["final_observation_confirmed"] = True
                break
            move = moves[i]
            row["move"] = move.uci()
            if move not in observed.legal_moves:
                raise ValueError("illegal replay move")
            if model is not None:
                # Inspect the moving or captured knight before committing a trajectory.
                srcset = [
                    chess.square_name(move.from_square),
                    chess.square_name(move.to_square),
                ]
                for src in srcset:
                    o = d["pieces"].get(src)
                    if not o or o["symbol"].lower() != "n":
                        continue
                    xy = np.array([o["x"], o["y"]])
                    T = active.camposes(sim, home)[0]["wrist"]
                    if not active.pregrasp(sim, xy, d["B"], T):
                        raise ValueError("unreachable knight observation " + src)
                    [(c, im)] = camera.observe(
                        sim, i, "-knight-" + src, ["wrist"], home
                    )
                    o.update(knight_measurement(model, c, im, d["B"], xy))
                link.start_q = sim.q.copy()
                evidence={k:d[k] for k in ("B","C","pieces","stock","pressed","point","clock_method","selected_piece_view") if k in d}
                evidence["start_q"]=link.start_q
                (out/f"{i:02}-measured.json").write_text(common.dump(evidence))
            t = time.monotonic()
            print("planning",i,move.uci(),flush=True)
            _, plans = pr.plan_actions(link, observed, move, d)
            row["plan_s"] = time.monotonic() - t
            print("executing in MuJoCo",i,round(row["plan_s"],3),flush=True)
            result = assess(sim, plans, journal, move)
            row.update(
                {k: v for k, v in result.items() if k not in ["pieces", "stock"]}
            )
            if not row["ok"]:
                raise ValueError("physical execution failed")
            row["virtual_turn_s"] = sim.d.time - physics_start
            row["wall_turn_s"] = time.monotonic() - turn_start
            prev = journal.copy()
            journal.push(move)
            report["completed"] += 1
            status.write_text(common.dump(report))
    except Exception as e:
        report["error"] = repr(e)
        raise
    finally:
        status.write_text(common.dump(report))
        camera.close()


if __name__ == "__main__":
    if os.environ.get("CHESS_TRACE_SECONDS"):
        import faulthandler
        faulthandler.dump_traceback_later(float(os.environ["CHESS_TRACE_SECONDS"]), repeat=True)
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("--game", type=int, choices=(6, 11, 12), default=6)
    a.add_argument(
        "--mode",
        choices=["trained", "legacy", "legacy-journal", "render-start"],
        default="trained",
    )
    a.add_argument("--weights", type=Path)
    a.add_argument("--no-mask-dedup", action="store_true",
                   help="Keep all piece masks from full frames and crops")
    a.add_argument("--render-cache", type=Path)
    a.add_argument("--blender", default="blender")
    a.add_argument("--metal", action="store_true")
    run(a.parse_args())
