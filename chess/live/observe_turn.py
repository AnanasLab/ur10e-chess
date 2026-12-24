"""One observation transaction. No state from the previous clock press is reused."""
import time
import cv2 as cv
import numpy as np
from active_view import camera_poses, ViewPlanner
from hand_state import manually_open
from hardware import check, width


class Observer:
    def __init__(self, feeds, model, session, log, current, move, aperture, watch):
        self.feeds, self.model, self.session, self.log = feeds, model, session, log
        self.current, self.move, self.aperture, self.watch = current, move, aperture, watch
        self.planner = ViewPlanner()
        self.search = self.scene = self.start_q = None

    def capture(self, mode, **kwargs):
        self.watch()
        feeds = self.feeds[:1] if mode == "knight" else self.feeds
        q = self.current()
        t = time.monotonic() + .2
        pictures = [f.read(t) for f in feeds]
        result = self.model.observe(feeds, pictures, poses=camera_poses(q), mode=mode, **kwargs)
        self.watch()
        stamp = str(time.time_ns())
        if mode in ("scene", "knight"):
            for i, image in enumerate(pictures):
                path = self.session / f"{stamp}-{i}.jpg"
                if not cv.imwrite(str(path), image, [cv.IMWRITE_JPEG_QUALITY, 97]):
                    raise OSError(str(path))
            result["stamp"] = stamp
        self.log("view", mode=mode, q=q, stamp=stamp, reason=result.get("reason"),
                 pressed=result.get("pressed"))
        return q, result

    def aim(self, kind, B, xy=None):
        self.watch()
        if self.move is None:
            pre = 0  # No gripper commands (including status scripts) during dry run.
        else:
            g = self.aperture()
            pre = g["POS"]
            check(g["OBJ"] == 3 or manually_open(g, width(pre)), "Захват занят")
        q = self.current()
        try:
            e = self.planner.observation(q, pre, B, kind, xy)
        except ValueError as exc:
            self.log("no_view", kind=kind, reason=str(exc))
            if kind == "knight":
                raise
            print(exc, flush=True)
            return False
        if e is None:
            return False
        self.log("view_plan", kind=kind, start=q, end=e["q"][-1], samples=len(e["q"]),
                 speed=e["peak_tcp"], seconds=e["seconds"], enabled=self.move is not None)
        label = dict(overview="Обзор по доске", alternate="Дополнительный ракурс",
                     knight="Крупный план коня")[kind]
        if self.move is None:
            print(f"{label}. Путь рассчитан, движение отключено.", flush=True)
            return False
        print(f"{label}. {e['seconds']:.2f} с.", flush=True)
        self.watch()
        self.move(e)
        return True

    def frame(self, request):
        self.start_q = self.scene = None
        alternate = request.get("alternate", False)
        if not alternate:
            self.search = None
            _, initial = self.capture("search")
            if "reason" in initial:
                return initial
            expected = True if request.get("white_only") else request.get("expected_turn")
            if expected is not None and initial["white_turn"] != expected:
                if request.get("white_only"):
                    return dict(pressed=initial["pressed"], reason="Ход чёрных. Жду переключения часов")
                return dict(reason="Часы не соответствуют стороне партии", retry_view=True)
            self.search = initial
        if self.search is None:
            return dict(reason="Нет исходного кадра для смены ракурса", retry_view=True)
        kind = "alternate" if alternate else "overview"
        moved = self.aim(kind, self.search["B"])
        q, reply = self.capture("scene", turn_clock=self.search["clock"])
        if "reason" in reply:
            return dict(reply, retry_view=True)
        if reply["white_turn"] != self.search["white_turn"]:
            self.search = None
            return dict(reason="Сторона часов изменилась во время обзора")
        self.start_q = q
        self.scene = reply["scene"]
        self.scene.update(view_kind=kind if moved else "current", view_q=q)
        return reply

    def inspect(self, square, xy, B):
        check(self.scene is not None and self.move is not None, "Нет активного обзора")
        self.aim("knight", B, xy)
        q, reply = self.capture("knight", B=B, xy=xy)
        if "reason" in reply:
            raise ValueError(f"{square}. {reply['reason']}")
        self.start_q = q
        self.log("knight_view", square=square, q=q, **reply)
        return reply

    def confirm(self):
        _, fresh = self.capture("clock")
        if "white_turn" not in fresh:
            print("Повторный кадр часов.", fresh.get("reason"), flush=True)
        return fresh.get("white_turn")
