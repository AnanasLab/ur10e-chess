"""Keep native Blender scenes resident and render independent cameras concurrently."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def camera_workers(available_mib, limit=4):
    # Leave room for the driver in addition to the measured 4 GiB per OptiX process.
    return max(n for n in (1, 2, 4) if n <= limit and (n == 1 or available_mib >= 2000 + 4000*n))


def free_mib():
    line = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
        "--format=csv,noheader,nounits"], text=True).splitlines()[0]
    return int(line)


def command(blender, source, device):
    return [str(blender), "-b", str(ROOT / "variable/v2/LightFit.blend"),
            "--disable-autoexec", "--python-exit-code", "1", "-P",
            str(ROOT / "variable/v2/render_lightfit.py"), "--", str(source), device, "--samples", "8"]


class BlenderWorker:
    def __init__(self, blender, device, log):
        self.log = log
        log.parent.mkdir(parents=True, exist_ok=True)
        read_fd, write_fd = os.pipe()
        self.done = os.fdopen(read_fd, "rb")
        env = dict(os.environ, CHESS_RENDER_ACK_FD=str(write_fd))
        try:
            with log.open("wb") as stream:
                self.process = subprocess.Popen(command(blender, "-", device), cwd=ROOT,
                    stdin=subprocess.PIPE, stdout=stream, stderr=subprocess.STDOUT,
                    env=env, pass_fds=(write_fd,))
        except BaseException:
            self.done.close()
            raise
        finally:
            os.close(write_fd)

    def render(self, jobs):
        for job in jobs:
            try:
                self.process.stdin.write((json.dumps(job, separators=(",", ":")) + "\n").encode())
                self.process.stdin.flush()
                line = self.done.readline()
            except BrokenPipeError:
                line = b""
            if not line:
                with self.log.open("rb") as stream:
                    stream.seek(max(0, self.log.stat().st_size - 3000))
                    tail = stream.read().decode(errors="replace")
                raise RuntimeError(f"Blender stopped before {job['output']}\n{tail}")
            if json.loads(line) != job["output"]:
                raise RuntimeError(f"Unexpected Blender completion for {job['output']}")

    def close(self):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.done.close()


class RenderPool:
    def __init__(self, blender, device, log_dir, count):
        if count not in (1, 2, 4):
            raise ValueError("Expected one, two or four camera workers")
        self.blender, self.device, self.log_dir, self.count = blender, device, log_dir, count
        self.workers = {}
        self.threads = ThreadPoolExecutor(max_workers=count)

    def render(self, jobs):
        groups = {}
        for job in jobs:
            camera = job["camera"]
            if self.count == 4:
                lane = {"wrist": 0, "shoulder_down": 1, "left": 2, "right": 3}[camera]
            elif self.count == 2:
                lane = int(camera in ("left", "right"))
            else:
                lane = 0
            groups.setdefault(lane, []).append(job)
        futures = []
        for lane, frames in groups.items():
            if lane not in self.workers:
                self.workers[lane] = BlenderWorker(self.blender, self.device, self.log_dir / f"worker-{lane}.log")
            futures.append(self.threads.submit(self.workers[lane].render, frames))
        for task in futures:
            task.result()

    def close(self):
        self.threads.shutdown(wait=True)
        for worker in self.workers.values():
            worker.close()
        self.workers.clear()
