"""Native OptiX renderer shared by processes in an offline experiment."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import signal
import subprocess
import time
import uuid

from native_renderer import RenderPool, camera_workers, free_mib


def atomic(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def request(manifest):
    queue = manifest.parent.parent / "render-requests"
    if not (queue / "online").is_file():
        return False
    ident = uuid.uuid4().hex
    result = queue / (ident + ".result")
    atomic(queue / (ident + ".request"), str(manifest.resolve()))
    while not result.exists():
        marker = queue / "online"
        if not marker.exists() or time.time() - marker.stat().st_mtime > 900:
            raise RuntimeError("native Blender worker lost while rendering " + manifest.name)
        time.sleep(.05)
    reply = json.loads(result.read_text())
    if reply["code"]:
        raise RuntimeError(reply["error"])
    return True


def read_jobs(path, base):
    if (path.parent.parent != base or
            not re.fullmatch(r"game(?:6|11|12)(?:-[\w-]+)?", path.parent.name) or
            path.suffix != ".jobs"):
        raise ValueError("invalid simulation manifest")
    jobs = [json.loads(line) for line in path.read_text().splitlines()]
    for job in jobs:
        output = Path(job["output"]).resolve()
        if output.parent != path.parent or output.suffix != ".jpg":
            raise ValueError("invalid simulation camera output")
    return jobs


def serve(base, blender, workers):
    base = base.resolve()
    queue = base / "render-requests"
    queue.mkdir(exist_ok=True)
    pool = None
    with (queue / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = queue / "online"
        marker.touch()
        try:
            while True:
                marker.touch()
                for req in sorted(queue.glob("*.request")):
                    result = req.with_suffix(".result")
                    if result.exists():
                        req.unlink()
                        continue
                    try:
                        manifest = Path(req.read_text()).resolve()
                        jobs = read_jobs(manifest, base)
                        start = time.monotonic()
                        limit = workers
                        required = 6100
                        while True:
                            if pool is None:
                                available = free_mib()
                                while available < required:
                                    marker.touch()
                                    time.sleep(2)
                                    available = free_mib()
                                count = camera_workers(available, limit)
                                pool = RenderPool(blender, "--gpu", queue, count)
                            try:
                                pool.render(jobs)
                                break
                            except (OSError, RuntimeError) as exc:
                                old_count = pool.count
                                pool.close()
                                pool = None
                                message = str(exc).lower()
                                if not any(tag in message for tag in ("out of gpu memory", "cuda_error_out_of_memory")):
                                    raise
                                if old_count > 1:
                                    limit = old_count // 2
                                else:
                                    available = free_mib()
                                    if available >= 22000:
                                        raise
                                    required = max(required + 1024, available + 1024)
                        reply = dict(code=0, game=manifest.parent.name, observation=manifest.stem,
                                     seconds=time.monotonic()-start, cameras=len(jobs),
                                     pids=[w.process.pid for w in pool.workers.values()], lanes=pool.count)
                    except (ValueError, KeyError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                        reply = dict(code=1, error=str(exc))
                    atomic(result, json.dumps(reply))
                    req.unlink()
                stops = (base / "production-outcome.txt", base / "evaluation-outcome.txt")
                if any(f.exists() and f.read_text().startswith("exit ") for f in stops):
                    break
                time.sleep(.05)
        finally:
            marker.unlink(missing_ok=True)
            if pool is not None:
                pool.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("blender", type=Path)
    ap.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    args = ap.parse_args()
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    serve(args.base, args.blender, args.workers)
