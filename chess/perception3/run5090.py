"""Resumable offline pipeline, to be run in the training environment on robot-lab."""

from pathlib import Path
import argparse, subprocess, sys, os, shutil, gzip, json, platform
from scenes import ROOT, sample
from data import read, package

D = Path(__file__).resolve().parent


def run(a):
    import torch, rfdetr

    if not torch.cuda.is_available() or "5090" not in torch.cuda.get_device_name():
        raise RuntimeError("GPU must be the requested 5090")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    os.chdir(ROOT)
    version = subprocess.check_output([a.blender, "-v"], text=True).splitlines()[0]
    (out / "environment.json").write_text(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                blender=version,
                python=sys.version,
                platform=platform.platform(),
                scenes=a.scenes,
                samples=a.samples,
            ),
            indent=2,
        )
    )
    # Independent Blender processes limit memory growth. Keep successful renders on retries.
    manifests = []
    for first in range(0, a.scenes, a.chunk):
        m = out / f"batch-{first:05}.jsonl.gz"
        if not m.exists():
            tmp = m.with_suffix(".tmp")
            with gzip.open(tmp, "wt") as f:
                for i in range(first, min(first + a.chunk, a.scenes)):
                    for j in sample(i, out):
                        print(json.dumps(j, separators=(",", ":")), file=f)
            tmp.replace(m)
        manifests.append(m)
    from render_queue import run as render_batches
    render_batches(out,a.blender,a.samples)
    ds = out / "dataset"
    ds.mkdir(exist_ok=True)
    if not (ds / "complete").exists():
        from label_batches import prepare
        prepare(out,manifests,ds)
    w = out / "weights"
    if not (w / "B.pt").exists() or not (w / "complete").exists():
        subprocess.run(
            [
                sys.executable,
                str(D / "train.py"),
                str(ds),
                str(w),
                "--epochs",
                str(a.epochs),
                "--b-epochs",
                str(a.b_epochs),
            ],
            check=True,
        )
        (w / "complete").touch()
    # The original camera archive may be mounted on a different computer.
    # Its availability is independent of the physics replay.
    pairs = Path(os.environ.get("CHESS_REAL_RUNS", str(ROOT / "runs")))
    if (pairs / "real-20261211-002213").is_dir():
        real = subprocess.run(
            [
                sys.executable,
                str(D / "evaluate.py"),
                str(out / "real.json"),
                "--weights",
                str(w),
            ]
        )
    else:
        archive = os.environ.get(
            "CHESS_VIDEO_RUNS", str(Path.home() / "chess-recordings")
        )
        real = subprocess.run(
            [
                sys.executable,
                str(D / "evaluate_video.py"),
                archive,
                str(w),
                str(out / "real.json"),
            ]
        )
    if real.returncode:
        print(
            "Real benchmark pending or failed; see real.json and worker log", flush=True
        )
    video_root=Path(os.environ.get("CHESS_VIDEO_RUNS",str(Path.home()/"chess-recordings")))
    if video_root.is_dir() and not (out/"real-heldout.json").exists():
        subprocess.run([sys.executable,str(D/"evaluate_video.py"),str(video_root),str(w),str(out/"real-heldout.json"),"--held-out"],check=True)
    game = subprocess.run(
        [
            sys.executable,
            str(D / "simulate6.py"),
            str(out / "game6"),
            "--blender",
            a.blender,
            "--weights",
            str(w),
        ]
    )
    subprocess.run(
        [
            sys.executable,
            str(D / "score_heldout.py"),
            str(out),
            str(out / "heldout.json"),
        ],
        check=True,
    )
    game.check_returncode()
    if real.returncode:
        raise RuntimeError("Real benchmark incomplete")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--blender", required=True)
    p.add_argument("--scenes", type=int, default=1000)
    p.add_argument("--chunk", type=int, default=10)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--b-epochs", type=int, default=18)
    run(p.parse_args())
