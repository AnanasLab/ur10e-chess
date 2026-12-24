"""One persistent GPU perception worker per live chess session."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import cv2
import numpy as np

from camera_rig import DEVICES, OVERVIEW


class OverviewPerception:
    def __init__(self):
        root = Path.home() / "chess-perception-experiments/lightfit-v3-dec11"
        script = Path(__file__).resolve()
        self.container = "chess-vision-" + uuid.uuid4().hex
        self.proc = subprocess.Popen([
            "docker", "run", "--rm", "-i", "--name", self.container,
            "--network", "none", "--gpus", "all", "--user", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{root}:{root}:ro", "-v", f"{script.parents[1]}:/play:ro",
            "-w", str(root), "-e", "PYTHONPATH=/play/perception3:/play:/play/live",
            "-e", "NO_ALBUMENTATIONS_UPDATE=1", "-e", "PYTORCH_KERNEL_CACHE_PATH=/tmp",
            "-e", "HOME=/tmp", "-e", f"XDG_CACHE_HOME={root}/experiment/ml-cache",
            "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "OPENBLAS_NUM_THREADS=1",
            "-e", "OMP_NUM_THREADS=2", "--entrypoint", str(root / "experiment/ml-env/bin/python"),
            "real2sim/gsplat:sm120", "-u", "/play/live/" + script.name,
        ], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            if not self.reply().get("ready"):
                raise RuntimeError("Не удалось загрузить модель зрения на 5090")
        except BaseException:
            self.close()
            raise

    def reply(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Процесс зрения завершился (docker {self.proc.poll()})")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def observe(self, feeds, pictures, *, mode="scene", poses=None, **options):
        cameras = []
        for feed, bgr in zip(feeds, pictures, strict=True):
            device = DEVICES[feed.i]
            cameras.append([device["stream"], device["serial"], bgr.shape])
        self.proc.stdin.write(json.dumps(dict(cameras=cameras, mode=mode, poses=poses, **options),
                                          default=lambda obj: obj.tolist(), allow_nan=False).encode() + b"\n")
        for im in pictures:
            self.proc.stdin.write(memoryview(np.ascontiguousarray(im)))
        self.proc.stdin.flush()
        return self.reply()

    def close(self):
        try:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "rm", "-f", self.container], stdout=subprocess.DEVNULL)
                self.proc.wait()
        finally:
            self.proc.stdout.close()


def response(model, request, source):
    from recorded_views import calibrated_view

    views = []
    for stream, serial, shape in request["cameras"]:
        bgr = np.frombuffer(source.read(int(np.prod(shape))), dtype=np.uint8).reshape(shape)
        cam, im = calibrated_view(stream, bgr, serial=serial)
        if request.get("poses") is not None:
            cam["T_world_cam"] = request["poses"][cam["camera"]]
        views.append((cam, im))
    mode = request.get("mode", "scene")
    ids = (OVERVIEW[0],) if mode == "knight" else OVERVIEW
    if tuple(c["serial"] for c, _ in views) != tuple(DEVICES[i]["serial"] for i in ids):
        raise RuntimeError("Неверный набор камер обзора")
    from turn_view import search, knight_measurement, clock_landmarks
    try:
        if mode == "knight":
            return dict(knight=knight_measurement(model, *views[0], np.array(request["B"]),
                                                  np.array(request["xy"])))
        if mode in ("search", "clock"):
            B, clock, wide = search(model, views)
            if clock is None:
                clock = clock_landmarks(model, views, wide, B)
            return dict(B=B, clock=clock, white_turn=clock["white_turn"], pressed=clock["pressed"])
        if mode != "scene":
            raise ValueError(mode)
        turn_clock = request.get("turn_clock")
        if turn_clock:
            turn_clock = dict(turn_clock, C=np.array(turn_clock["C"]),
                              point=np.array(turn_clock["point"]))
        scene = model.observe(views, turn_clock=turn_clock)
    except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        return dict(reason=str(exc))
    if "white_turn" not in scene:
        return dict(reason=scene.get("clock_error", "Жду читаемые часы"))

    scene["cameras"] = [cam for cam, _ in views]
    # The planner uses distances to occupied pixels. Their zero set reconstructs
    # the same OpenCV distance transform without sending four float images.
    masks = []
    for cam, distance in scene.pop("placement_views"):
        ok, data = cv2.imencode(".png", (distance > 0).astype("uint8"))
        if not ok:
            raise RuntimeError("Ошибка кодирования маски стола")
        masks.append([cam, base64.b64encode(data).decode()])
    scene["free_masks"] = masks
    return dict(scene=scene, white_turn=scene["white_turn"], pressed=scene["pressed"])


def serve():
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    from engine import Engine

    root = Path("experiment/rig-adapt/weights")
    model = Engine(root / "A/checkpoint_best_total.pth", root / "B.pt")
    print('{"ready":true}', file=protocol, flush=True)
    source = sys.stdin.buffer
    while line := source.readline():
        try:
            reply = response(model, json.loads(line), source)
            print(json.dumps(reply, default=lambda x: x.tolist(), allow_nan=False),
                  file=protocol, flush=True)
        except Exception as exc:
            print(json.dumps(dict(error=f"{type(exc).__name__}: {exc}")), file=protocol, flush=True)
            raise


if __name__ == "__main__":
    serve()
