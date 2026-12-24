import subprocess, json, time, contextlib, sys, os
from pathlib import Path
from live.speed import speed_cm_s

HERE = Path(__file__).resolve().parent
class PlanRejected(RuntimeError):
    pass


class Disconnected(RuntimeError):
    pass


class Link:
    active_views = True
    knight_closeup = False

    @staticmethod
    def grasp_options(action, B):
        from placements import options
        yield from options(action, B)

    def __init__(self, play=False, moderate=False, replay=False, *, speed=None, folder=None):
        self.profile = "moderate" if moderate else "standard"
        default = 40 if moderate else 30
        self.speed = speed_cm_s(default if speed is None else speed)
        self.replay=11 if replay is True else (replay or None)
        self.recording=False
        self.play = play
        self.folder = folder
        self.connect()

    def connect(self):
        # Private pipes on the same host. Closing the parent also notifies
        # station.watch() during a movement. No retry of a partial action.
        args = [sys.executable, "-u", str(HERE / "live/station.py")]
        if self.play:
            args.append("--play")
        if self.replay:
            args.append(f"--replay-{self.replay}")
        env = dict(os.environ, CHESS_PROFILE=self.profile, CHESS_SPEED_CM_S=str(self.speed))
        if self.folder:
            env["CHESS_SESSION"] = str(self.folder)
        self.p = subprocess.Popen(
            args, cwd=HERE / "live", env=env, start_new_session=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def request(self, op, **kw):
        try:
            print(json.dumps(dict(op=op, **kw), default=lambda x: x.tolist()),
                  file=self.p.stdin, flush=True)
            line = self.p.stdout.readline()
        except (BrokenPipeError, ConnectionResetError):
            line = ""
        if not line.endswith("\n"):
            reason = "Локальный процесс управления завершился."
            if op in ("execute", "continue", "return_overview"):
                reason += " Движение не подтверждено. Команда не повторялась. Проверьте руку и часы."
            raise Disconnected(reason)
        try:
            r = json.loads(line)
        except json.JSONDecodeError as ex:
            raise Disconnected(f"Некорректный ответ стенда на {op}: {line[:160]!r}. Команда не повторялась.") from ex
        if "rejected" in r:
            raise PlanRejected(r["rejected"])
        if "error" in r:
            raise RuntimeError(r["error"] or r["trace"])
        return r

    def frame(self, white_only=False, *, alternate=False, expected_turn=None):
        r = self.request("frame", white_only=white_only, alternate=alternate,
                         expected_turn=expected_turn)
        self.status = r.get("reason", "Жду переключения часов" if "pressed" in r else "Жду читаемые часы")
        if "scene" not in r:
            if r.get("retry_view"):
                raise ValueError(self.status)
            return None, False
        return r, True

    def close(self):
        with contextlib.suppress(BrokenPipeError):
            self.p.stdin.close()
        try:
            self.p.wait(timeout=35 if getattr(self,"recording",False) else 6)
        except subprocess.TimeoutExpired:
            self.p.terminate()
            self.p.wait()
        self.p.stdout.close()
