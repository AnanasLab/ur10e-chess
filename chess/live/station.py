"""The on-stand game process owns this private pipe and the arm session."""

import pathlib, contextlib, fcntl, json, os, select, signal, sys, time, traceback
# Only protocol replies may reach the local planner. This also isolates native
# libraries and subprocesses that write directly to file descriptor 1.
protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
import cv2 as cv, numpy as np
import real_clock, clock_motion
from return_path import ReturnPlanner
from hardware import load, Plan, home, ROOT, width, check
from driver import Driver, ready, state, verify
from grip import run_station, sample_state
from hand_state import manually_open
from cameras import open_overview, camera_service_idle
from multiview import OverviewPerception
if "CHESS_ML_LIB" in os.environ:
    sys.path.append(os.environ["CHESS_ML_LIB"])
from observe_turn import Observer

import argparse
from speed import PROFILE,TCP_LIMIT,ACCELERATION
from recording import Recording, plain
parser=argparse.ArgumentParser()
parser.add_argument("--play",action="store_true")
replay = parser.add_mutually_exclusive_group()
for number in (6, 11):
    replay.add_argument(f"--replay-{number}", dest="replay", action="store_const", const=number)
args=parser.parse_args()
allow=args.play
recording=None


def send(**kw):
    print(json.dumps(kw, default=plain), file=protocol, flush=True)


def log(event, **kw):
    if recording is not None and event in ("move","press","confirmed","snapshot","error","stop","knight_view","view","view_plan","no_view"):
        recording.log(event,**kw)
    history.write(
        json.dumps(dict(time=time.time(), event=event, **kw), default=plain) + "\n"
    )


def stop(*args):
    raise KeyboardInterrupt


def watch():
    if (ROOT / "STOP").exists() or poll.poll(0):
        raise KeyboardInterrupt("stop or game process disconnected")


def idle():
    s = state()
    verify(s, np.array(home["q"]), np.array(home["offset"]))
    return s


def scan_table(grid):
    from table_depth import capture

    try:
        if camera_service_idle():
            log("return_depth", cameras=capture(grid, cams))
    except (ImportError, OSError, RuntimeError, ValueError, cv.error) as ex:
        # Keep unseen volume occupied if no registered depth is available.
        log("return_depth_unavailable", reason=str(ex))


def return_overview():
    ready()
    watch()
    r = state()
    verify(r, r["q"], np.array(home["offset"]))
    if allow:
        g = grip()
        check(
            g["OBJ"] == 3 or manually_open(g, width(g["POS"])),
            "Захват может удерживать фигуру. Перед возвратом освободите и раскройте его.",
        )
        pre = g["POS"]
        r = state()
    else:
        # No controller scripts in observe mode. Simulate an open hand.
        pre = 0
    route = ReturnPlanner(scan_table).route(r["q"], pre, watch)
    if allow:
        log(
            "return_overview", start=r["q"], pre=pre, phases=[e["phase"] for e in route]
        )
        for edge in route:
            watch()
            driver.move(edge)
        idle()
        log("overview_restored")
    return dict(
        moved=allow,
        pre=pre,
        samples=sum(len(e["q"]) for e in route),
        phases=[e["phase"] for e in route],
        seconds=sum(e["seconds"] for e in route),
    )


def grip():
    g = sample_state(driver, state()["q"])
    log("gripper", **g)
    check((g["ACT"], g["STA"], g["FLT"]) == (1, 3, 0), "gripper fault")
    return g


def jaw(target, joints, holding=None, release=False, measured=None):
    g = grip() if measured is None else measured
    resume = manually_open(g, width(g["POS"]))
    check(
        resume or g["OBJ"] == 3 or (release and g["OBJ"] == 2), "unexpected held object"
    )
    while True:
        n = int(np.clip(target, g["POS"] - 45, g["POS"] + 45))
        g = run_station(
            driver, joints, n, g["POS"], release=release, resume_open=resume
        )
        resume = False
        log("jaw", **g)
        check(
            g["FLT"] == 0 and g["PRE"] == n and g["SPE"] == 12 and g["FOR"] == 0,
            "gripper settings",
        )
        if holding is not None and n == target:
            check_hold(g, holding)
            return
        check(g["OBJ"] == 3 and abs(g["POS"] - n) <= 5, "gap not reached")
        if n == target:
            return


def check_hold(g, expected_width):
    check(
        g["OBJ"] == 2 and abs(width(g["POS"]) - expected_width) < 0.0055,
        f"Захват не подтверждён. OBJ={g['OBJ']}, раскрытие {width(g['POS'])*1000:.1f} мм, ожидается {expected_width*1000:.1f} мм",
    )


def press(e):
    prelude, body = clock_motion.script(e)
    q = e["q"]
    result = driver.command(
        q[0],
        body,
        dict(e, q=np.vstack([q, q[::-1]]), return_to=e["start"]),
        prelude=prelude,
    )
    log("press", **result)


def execute():
    check(allow, "read only")
    watch()
    previous_gap = None
    for plan in pending:
        watch()
        target = plan["edges"][0]["pre"]
        if target != previous_gap:
            jaw(target, plan["edges"][0]["q"][0])
        run_edges(plan)
        previous_gap = target
    return dict(state=idle())


def run_edges(plan):
    j = plan["job"]
    for e in plan["edges"]:
        watch()
        phase = e["phase"]
        log("move", phase=phase)
        if phase == "press":
            press(e)
        elif phase == "place" and "dt" in e:
            valid = [i for i in range(227) if abs(width(i) - j["width"]) < 0.0055]
            driver.move(e, holding=(min(valid), max(valid)))
        else:
            driver.move(e)
        if phase == "high" and e["pre"] != 218:
            jaw(218, e["q"][-1])
        if phase == "lower":
            jaw(j["close"], e["q"][-1], holding=j["width"])
        if phase in ("lift", "carry", "place"):
            measured = grip()
            check_hold(measured, j["width"])
        if phase == "place":
            jaw(j["open"], e["q"][-1], release=True, measured=measured)


cams = load("cameras.json")
session = pathlib.Path(os.environ.get("CHESS_SESSION", ROOT))


def current():
    r = state()
    verify(r, None, np.asarray(home["offset"]))
    return r["q"]


def move_view(edge):
    check(allow, "read only")
    ready()
    watch()
    verify(state(), edge["q"][0], np.asarray(home["offset"]))
    driver.move(edge)
    verify(state(), edge["q"][-1], np.asarray(home["offset"]))


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGHUP, stop)
poll = select.poll()
poll.register(sys.stdin, select.POLLIN | select.POLLHUP | select.POLLERR)
with contextlib.ExitStack() as stack:
    lock = stack.enter_context(
        (pathlib.Path.home() / "basketball/.policy.lock").open("a")
    )
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    history = stack.enter_context((session / "events.jsonl").open("a", buffering=1))
    driver = Driver(home, watch, log)
    planner = Plan()
    pending = None
    observed_side = None
    observer = None
    feeds = []
    perception = None
    for line in sys.stdin:
        try:
            req = json.loads(line)
            op = req["op"]
            if op == "config":
                send(profile=PROFILE,limit=TCP_LIMIT,acceleration=ACCELERATION,replay=args.replay)
            elif op == "record":
                check(not feeds and recording is None,"recording already started")
                recording=stack.enter_context(contextlib.closing(Recording(f"game{args.replay}" if args.replay else "play")))
                feeds=recording.open()
                recording.log("profile",profile=PROFILE,limit=TCP_LIMIT,acceleration=ACCELERATION)
                send(folder=str(recording.folder),cameras=[i for i in recording.feeds],warnings=recording.warnings)
            elif op == "marker":
                check(recording is not None,"no recording")
                recording.log("ply",**req["data"])
                send(saved=True)
            elif op == "pose":
                if allow:
                    ready()
                r = state()
                verify(r, r["q"], np.array(home["offset"]))
                send(q=r["q"], overview=bool(np.max(abs(r["q"] - planner.q)) < 0.002))
            elif op == "return_overview":
                pending = observed_side = None
                send(**return_overview())
            elif op == "frame":
                watch()
                if not feeds:
                    check(camera_service_idle(), "cameras busy")
                    feeds = open_overview(lambda feed: stack.callback(feed.close))
                if perception is None:
                    perception = stack.enter_context(contextlib.closing(OverviewPerception()))
                    observer = Observer(feeds, perception, session, log, current,
                                        move_view if allow else None, grip, watch)
                pending = observed_side = None
                if recording is not None:
                    recording.check()
                reading = observer.frame(req)
                if "scene" in reading:
                    observed_side = reading["white_turn"]
                    log("snapshot", pressed=reading["pressed"], cameras=reading["scene"]["cameras"],
                        view=reading["scene"]["view_kind"], stamp=reading["stamp"])
                send(**reading)
            elif op == "result_frame":
                pending = observed_side = None
                _, reading = observer.capture("scene")
                send(**reading)
            elif op == "knight":
                check(allow and observed_side is not None and (args.replay or observed_side),
                      "Нет снимка для активной стороны")
                pending = None
                send(**observer.inspect(req["square"], req["xy"], req["B"]))
            elif op == "plan":
                if not req.get("append"):
                    pending = []
                check(pending is not None, "missing turn")
                previous = pending[-1] if pending else None
                check(
                    previous is None or previous["job"]["kind"] == "transfer",
                    "turn complete",
                )
                try:
                    plan = planner.make(req["job"], previous, start_q=observer.start_q)
                except ValueError as ex:
                    pending = None
                    send(rejected=str(ex))
                    continue
                pending.append(plan)
                send(plan=plan)
            elif op in ("verify_only", "execute"):
                check(observed_side is not None and (args.replay or observed_side),"Нет снимка для активной стороны")
                if args.replay:
                    check(req.get("white") is observed_side,"Часы не соответствуют стороне партии")
                if recording is not None:recording.check()
                check(
                    pending and pending[-1]["job"]["kind"] == "press", "incomplete turn"
                )
                if observer.confirm() != observed_side:
                    # Invalidate the plan and all per-turn observations together.
                    pending = observed_side = None
                    send(rescan=True)
                    continue
                if op == "verify_only":
                    send(verified=True, job=pending[0]["job"])
                    continue
                ready()
                log("confirmed", transfers=len(pending) - 1)
                result = execute()
                observed_side = None
                pending = None
                if recording is not None:recording.check()
                send(**result)
            else:
                raise ValueError(op)
        except Exception as ex:
            trace = traceback.format_exc()
            with contextlib.suppress(Exception):
                log("error", error=str(ex), trace=trace)
            send(error=str(ex), trace=trace)
            break
