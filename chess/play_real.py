"""Play from the calibrated four-camera observation produced on the stand."""

import base64, argparse, contextlib, json, shutil, time, sys, os, signal
from pathlib import Path
if "CHESS_ML_LIB" in os.environ:
    sys.path.append(os.environ["CHESS_ML_LIB"])
sys.path.insert(0, str(Path(__file__).resolve().parent / "perception3"))
import cv2, numpy as np, chess, chess.engine, chess.pgn
from real_io import Link, HERE, PlanRejected
from live.speed import speed_cm_s
from position import resolve, raw, initial as position
from real_plan import audit, transfers, button, one
from players import expected, symbols, MissingPromotion
from game import remember
import grasp_angles


def require(test, why):
    if not test:
        raise RuntimeError(why)


def signature(items):
    return {s: k.isupper() for s, k in items.items()}


def snapshot(link, reserved, folder, white_only=False, *, alternate=False, expected_turn=None):
    last = None
    while True:
        start = time.monotonic()
        if getattr(link, "active_views", False) is True:
            packet, ready = link.frame(white_only=white_only, alternate=alternate,
                                       expected_turn=expected_turn)
        else:
            packet, ready = link.frame(white_only=white_only)
        if not ready:
            if link.status != last:
                print(link.status, flush=True)
                last = link.status
            continue
        d = packet["scene"]
        if "view_kind" in d:
            elapsed = sum(d["timings_s"].values())
            print(f"Ракурс {d['view_kind']}, распознавание позиции {elapsed:.2f} с.", flush=True)
        cameras = ", ".join(c["camera"] for c in d["cameras"])
        print(f"Обзор и распознавание за {time.monotonic()-start:.2f} с. Камеры: {cameras}", flush=True)
        stamp = packet.get("stamp", str(time.time_ns()))
        for i, jpeg in enumerate(packet.get("images", [])):
            (folder / f"{stamp}-{i}.jpg").write_bytes(base64.b64decode(jpeg))
        d["reserved"] = [*d["reserved"], *reserved]
        (folder / f"{stamp}.json").write_text(
            json.dumps(d, default=lambda x: x.tolist(), indent=2)
        )
        for key in ("B", "C", "point"):
            d[key] = np.asarray(d[key], dtype=float)
        d["placement_views"] = []
        for cam, encoded in d.pop("free_masks"):
            free = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_GRAYSCALE)
            d["placement_views"].append((cam, cv2.distanceTransform(free, cv2.DIST_L2, 5)))
        return d


def read_position(link, folder, reserved, previous, *, white_only=False, journal=None,
                  resume=None, capture=snapshot):
    """Match only measured squares. The scheduled reply is never an input to resolve."""
    for alternate in (False, True):
        try:
            expected_turn = journal.turn if journal is not None and resume is None else None
            d = capture(link, reserved, folder, white_only=white_only, alternate=alternate,
                        expected_turn=expected_turn)
            prior = previous
            if resume is not None:
                journal = resume(d)
                prior = journal.copy()
                if prior.move_stack:
                    prior.pop()
            if prior is None:
                b = position(d)
            else:
                b, why = resolve(d, prior)
                if b is None:
                    raise ValueError(why)
            if journal is not None and (b.board_fen(), b.turn) != (journal.board_fen(), journal.turn):
                raise ValueError("Позиция или часы не совпадают с завершённым ходом")
            for sq, symbol in raw(b).items():
                d["pieces"][sq]["symbol"] = symbol
            return b, d
        except ValueError as exc:
            if alternate or not link.play:
                raise
            print(f"Неоднозначный обзор. {exc}", flush=True)


def inspect_knights(link, actions, d):
    # All observations precede the first transfer. A captured knight is still
    # present, and no part of a capture can be repeated after re-planning.
    for job, seen, key, _, _ in actions:
        if job["symbol"].lower() != "n":
            continue
        piece = seen[key]
        xy = [piece["x"], piece["y"]]
        reply = link.request("knight", square=key, xy=xy, B=d["B"])
        pose = reply["knight"]
        print(f"Конь {key}, ось головы {np.degrees(pose['yaw']):.1f}°.", flush=True)
        if key in d["pieces"]:
            d["pieces"][key].update(pose)
        else:
            d["stock"][int(key.removeprefix("table"))].update(pose)


def after_placement(action):
    _, seen, src, _, _ = action
    final = dict(seen)
    final.pop(src)
    final["placed"] = grasp_angles.placed(action)
    return final


def plan_actions(link, b, move, d, *, remainder=None):
    if remainder is None and getattr(link, "active_views", False) is True and link.play:
        inspect_knights(link, transfers(b, move, d), d)
    start = time.monotonic()
    rejected = []
    while True:
        actions = list(remainder) if remainder is not None else list(transfers(b, move, dict(d, excluded=rejected)))
        plans = []
        samples = 0
        retry = False
        for i, action in enumerate(actions):
            last = i == len(actions) - 1
            reason = ValueError(f"Нет свободного подхода к {action[2]}")
            blocked = set()
            choose=getattr(link,"grasp_options",grasp_angles.options)
            for proposed in choose(action, d["B"]):
                job, seen, src, _, _ = proposed
                if job["axis_deg"] in blocked:
                    continue
                if job["symbol"].lower() == "n" and getattr(link, "knight_closeup", False) is True:
                    job["refined"] = remainder is not None and i == 0
                    job["inspect"] = not job["refined"]
                job["defer"] = (
                    last or job["symbol"].lower() == actions[i + 1][0]["symbol"].lower()
                )
                try:
                    if retry:
                        # Rebuild the pending queue after a rejected candidate.
                        for n, prev in enumerate(plans):
                            again = link.request("plan", job=prev["job"], append=n > 0)[
                                "plan"
                            ]
                            require(again == prev, "Изменился ранее проверенный план")
                    p = link.request("plan", job=job, append=i > 0)["plan"]
                    if plans:
                        require(
                            np.allclose(
                                plans[-1]["edges"][-1]["q"][-1], p["edges"][0]["q"][0]
                            ),
                            "Разрыв траектории",
                        )
                    samples += audit(p, d, seen, src)
                    if last:
                        clock_plan = link.request("plan", job=button(d), append=True)[
                            "plan"
                        ]
                        require(
                            np.allclose(
                                p["edges"][-1]["q"][-1], clock_plan["edges"][0]["q"][0]
                            ),
                            "Разрыв траектории",
                        )
                        samples += audit(clock_plan, d, after_placement(proposed))
                    plans.append(p)
                    actions[i] = proposed
                    grasp_angles.propagate(proposed, actions[i + 1 :])
                    retry = False
                    break
                except (PlanRejected, ValueError) as ex:
                    report=getattr(link, "on_rejection", None)
                    if report is not None:
                        report(job,ex)
                    if str(ex).startswith("Контакт lower "):
                        blocked.add(job["axis_deg"])
                    reason = ex
                    retry = True
            else:
                parking = next((a for a in actions[: i + 1] if a[4] < 0), None)
                if parking is None or remainder is not None:
                    raise reason
                rejected.append(parking[3])
                break
        else:
            plans.append(clock_plan)
            edges = [e for plan in plans for e in plan["edges"]]
            homes = [i for i, e in enumerate(edges) if e["phase"] == "home"]
            require(homes == [len(edges) - 1], "Ожидается один возврат после часов")
            print(
                f"Весь ход и часы проверены за {time.monotonic()-start:.2f} с "
                f"({samples} положений). Возврат в обзор после часов.",
                flush=True,
            )
            return actions, plans


def execute_turn(link, actions, d, folder, **kwargs):
    reply = link.request("execute", **kwargs)
    if getattr(link, "active_views", False) is True:
        return reply
    import knight_close
    first = 0
    while isinstance(reply, dict) and reply.get("inspect"):
        first += reply["index"]
        _, seen, src, dst, z = actions[first]
        piece = seen[src]
        require(piece["symbol"].lower() == "n", "Неожиданный запрос снимка коня")
        image = cv2.imdecode(np.frombuffer(base64.b64decode(reply["image"]), np.uint8),
                             cv2.IMREAD_COLOR)
        require(image is not None, "Нет кадра кисти перед захватом")
        chip = knight_close.head_view(image[:, :, ::-1], reply["tcp"], d["B"], piece)
        stem = folder / f"knight-{time.time_ns()}-{src}"
        cv2.imwrite(str(stem) + ".png", chip[:, :, ::-1])
        old = piece["yaw"]
        yaw, center, score = knight_close.axis(chip, piece["symbol"].isupper())
        print(f"Конь {src}, обзор {np.degrees(old):.1f}°, перед захватом "
              f"{np.degrees(yaw):.1f}°. Проверяю остаток хода.", flush=True)
        seen[src] = dict(piece, yaw=yaw)
        # Rebuild from unrotated board coordinates. A previous capture, if any,
        # has already happened and is never placed back in the command queue.
        rest = [one(d, objects, key, target, height)
                for _, objects, key, target, height in actions[first:]]
        updated, plans = plan_actions(link, None, None, d, remainder=rest)
        actions[first:] = updated
        stem.with_suffix(".plan").write_text(json.dumps(plans))
        stem.with_suffix(".json").write_text(json.dumps(dict(
            square=src, overview=old, yaw=yaw, center=center.tolist(), score=score,
            tcp=reply["tcp"], q=reply["q"])))
        reply = link.request("continue", **kwargs)
    return reply


def play(link, engine, folder, once, *, moves=None):
    reserved = []
    just_placed = previous = None
    while True:
        if getattr(link, "active_views", False) is True:
            b, d = read_position(link, folder, reserved, previous, white_only=not once)
        else:
            d = snapshot(link, reserved, folder, white_only=not once)
            b = position(d)
        print(b, flush=True)
        if not b.turn:
            print("Ход чёрных.", flush=True)
            return
        require(signature(expected(b)) != just_placed,
                "Часы не переключились. На доске тот же ход белых.")
        if b.is_game_over():
            print(b.result())
            return
        move = engine.play(b, chess.engine.Limit(depth=12)).move
        print("Белые", b.san(move), flush=True)
        actions, plans = plan_actions(link, b, move, d)
        (folder / f"{time.time_ns()}.plan").write_text(json.dumps(plans))
        if once:
            result = link.request("verify_only")
            if result.get("rescan"):
                continue
            selected = result["job"]
            require(all(np.allclose(selected[k], actions[0][0][k]) for k in ("src", "dst")),
                    "На стенде выбран другой перенос")
            print("Часы подтверждают ход белых. Движение отключено.")
            return
        print("Выполняю ход и нажимаю часы. Держитесь вне рабочей зоны.", flush=True)
        result = execute_turn(link, actions, d, folder)
        if isinstance(result, dict) and result.get("rescan"):
            print("Перечитываю доску и часы.", flush=True)
            continue
        for _, seen, src, dst, z in actions:
            remember(reserved, seen, src, dst, z)
        b.push(move)
        previous = b.copy()
        just_placed = signature(expected(b))
        with (folder / "moves.txt").open("a") as log:
            print(b.fen(), file=log)
        print("Рука в обзоре. Смотрю на часы.", flush=True)
        if moves is not None:
            moves -= 1
            if not moves:
                finish_session(link, folder, b)
                return
        if b.is_game_over():
            print(b.result())
            return


def finish_session(link, folder, board):
    """A read-only last look. Do not start another approach, even if the image is unclear."""
    print("Лимит ходов достигнут. Рука в обзоре. Сверяю доску и часы без движения.", flush=True)
    reply = link.request("result_frame")
    scene = reply.get("scene")
    if scene is None:
        raise RuntimeError("Итоговый кадр не распознан. " + reply.get("reason", "Проверьте доску и часы."))
    (folder / "result.json").write_text(json.dumps(scene, ensure_ascii=False))
    require(scene["white_turn"] == board.turn, "Переключение часов не подтверждено. Сеанс завершён.")
    require(any(not v.get("duplicates") and signature(raw(board)) == signature(
                    {s: p["symbol"] for s, p in v["pieces"].items()})
                for v in (scene, scene.get("other_piece_view")) if v),
            "Фигуры на доске не совпали с ожидаемыми клетками и цветами. Сеанс завершён.")
    print("Клетки, цвета и переключение часов подтверждены. Сеанс завершён.", flush=True)


def startup(link, live):
    if link.request("pose")["overview"]:
        return True
    if not live and getattr(link, "active_views", False) is True:
        print("Неподвижная проверка из измеренной позы.", flush=True)
        return True
    if live:
        print("Возвращаю руку в обзор из текущей позы. Держитесь вне рабочей зоны.", flush=True)
    result = link.request("return_overview")
    if not result["moved"]:
        print(f"Расчёт возврата с раскрытым захватом, {result['samples']} положений. Движение отключено.")
        return False
    print("Обзорная поза подтверждена. Читаю доску и часы.", flush=True)
    return True


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--observe", action="store_true", help="Без движения руки")
    mode.add_argument("--play", action="store_true")
    p.add_argument("--moderate",action="store_true",help="40 см/с, 1 м/с² для переноса")
    p.add_argument("--speed", type=float, metavar="СМ/С", help="Предел скорости TCP в см/с, до 40 включительно")
    replay = p.add_mutually_exclusive_group()
    for number in (6, 11):
        replay.add_argument(f"--replay-{number}", dest="replay", action="store_const",
                            const=number, help=f"Партия {number}, обе стороны и запись")
    p.add_argument("--record",action="store_true",help="Записать камеры на Sorbonne")
    p.add_argument("--resume", action="store_true", help="Продолжить повтор по доске и часам")
    p.add_argument("--moves", type=int, metavar="N", help="Количество ходов робота за этот сеанс")
    args = p.parse_args()
    if args.moves is not None and args.moves < 1:
        p.error("--moves требует целое число от 1")
    if args.speed is not None:
        try:
            speed_cm_s(args.speed)
        except ValueError as ex:
            p.error(str(ex))
    if args.resume and not args.replay:
        p.error("--resume применяется только при повторе партии")
    folder = Path(os.environ.get("CHESS_RUNS", HERE / "runs")) / (time.strftime("real-%Y%m%d-%H%M%S") + f"-{os.getpid()}")
    print("Сеанс на стенде", folder, flush=True)
    if not args.replay:
        require(shutil.which("stockfish") is not None, "Stockfish не установлен")
    folder.mkdir(parents=True, exist_ok=True)
    if args.replay:
        import replay11
        replay11.game(args.replay)
        start = "Продолжаю по доске и часам." if args.resume else "Начальная расстановка, ход белых."
        print(f"Партия {args.replay}. {start} Рука играет за обе стороны без пауз для человека.")
    else:
        print("Белые — робот. Освободите доску до переключения часов.")
    print("Оставайтесь вне рабочей зоны. Ctrl+C для остановки сеанса." if args.play else "Проверка без движения.")
    if args.moves is not None:
        print(f"Лимит ходов робота за этот сеанс — {args.moves}.", flush=True)
    with contextlib.closing(Link(args.play,args.moderate,args.replay,speed=args.speed,folder=folder)) as link:
        config=link.request("config")
        require(config["profile"] == link.profile and config["replay"] == args.replay
                and config["limit"] == link.speed / 100, "Профиль или скорость стенда не совпадают")
        print(f"Предел TCP {link.speed:g} см/с, ускорение {config['acceleration']} м/с².",flush=True)
        if not startup(link,args.play):return
        if args.record or args.replay:
            recording=link.request("record")
            link.recording=True
            print("Запись на robot-lab",recording["folder"],flush=True)
            (folder/"recording.json").write_text(json.dumps(recording))
        if args.replay:
            replay11.run(link,folder,args.play,args.replay,resume=args.resume,limit=args.moves)
        else:
            with chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish")) as engine:
                play(link,engine,folder,not args.play,moves=args.moves)


if __name__ == "__main__":
    def interrupt(*args):
        raise KeyboardInterrupt
    signal.signal(signal.SIGHUP, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        main()
    except KeyboardInterrupt:
        print("Остановка сеанса.")
    except (RuntimeError, ValueError, MissingPromotion) as ex:
        sys.exit(str(ex))
