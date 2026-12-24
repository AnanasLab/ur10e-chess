"""Export observed MuJoCo geometry to Cycles. Return only RGB to perception."""

from pathlib import Path
import os, json, subprocess, tempfile, shutil
import numpy as np

HERE = Path(__file__).resolve().parent
L = json.loads((HERE / "layout.json").read_text())


def state(m, d, pieces, output, seed=None):
    def pose(b):
        t = np.eye(4)
        t[:3, :3] = b.xmat.reshape(3, 3)
        t[:3, 3] = b.xpos
        return t

    cam = d.cam("wrist")
    return dict(
        T_world_board=pose(d.body("board")).tolist(),
        T_world_clock=pose(d.body("clock")).tolist(),
        tilt=float(d.joint("clock_tilt").qpos[0]),
        pieces=[dict(symbol=k, T=pose(d.body(n)).tolist()) for n, k in pieces.items()],
        T_world_cam=(pose(cam) @ np.diag([1, -1, -1, 1])).tolist(),
        K=L["camera"]["K"],
        size=L["camera"]["size"],
        hand={
            n: pose(d.body(n)).tolist()
            for n in json.loads((HERE / "photo_hand.json").read_text())
        },
        seed=seed,
        output=str(output),
    )


class Worker:
    """One local Blender process per caller, closed on context exit."""

    def __init__(self, samples=6):
        exe = (
            os.environ.get("BLENDER")
            or shutil.which("blender")
            or "/Volumes/Blender/Blender.app/Contents/MacOS/Blender"
        )
        args = [
            exe,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "-P",
            str(HERE / "photo_cycles.py"),
            "--",
            "-",
            "--samples",
            str(samples),
        ]
        device = os.environ.get(
            "PHOTO_DEVICE", "metal" if os.uname().sysname == "Darwin" else "cpu"
        )
        if device != "cpu":
            args.append("--" + device)
        self.tmp = tempfile.TemporaryDirectory()
        self.process = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

    def frame(self, job):
        import cv2, collections

        path = Path(self.tmp.name) / "frame.png"
        print(
            json.dumps(dict(job, output=str(path))), file=self.process.stdin, flush=True
        )
        tail = collections.deque(maxlen=16)
        for line in self.process.stdout:
            tail.append(line)
            if line.startswith("PHOTO "):
                return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        raise RuntimeError("Cycles exited: " + "".join(tail))

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait()
        self.tmp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


_workers = {}


def render(m, d, pieces, seed=None, samples=6):
    import atexit

    if samples not in _workers:
        worker = _workers[samples] = Worker(samples)
        atexit.register(worker.close)
    return _workers[samples].frame(state(m, d, pieces, "", seed))
