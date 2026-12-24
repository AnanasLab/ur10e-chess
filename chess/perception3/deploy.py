"""Send the offline experiment to its dedicated checkout, then start one worker."""

from pathlib import Path
import argparse, subprocess, tempfile, tarfile,os,hashlib,sys

P = Path(__file__).resolve().parents[1]
HOST = os.environ.get("CHESS_SSH_HOST", "robot-lab")
REMOTE = "chess-perception-experiments/lightfit-v3-dec11"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", HOST]


def files():
    paths = set()
    for pattern in [
        "*.py",
        "arm_model.json",
        "layout.json",
        "real_clock.json",
        "refine_camera.json",
        "vision_cal.json",
        "photo_wood.jpg",
        "vision_*.onnx",
        "photo_templates.npz",
        "templates.npz",
        "perception3/*.py",
        "perception3/*.c",
        "perception3/*.sh",
        "perception3/README.md",
        "assets/**/*",
        "arm_visual/**/*",
        "match6/game.pgn",
        "match11/game.pgn",
        "match11/*.py",
        "match12/game.pgn",
        "moderate/*.py",
        "speedstudy/*.py",
        "live/*.py",
        "live/*.json",
        "variable/*.py",
        "variable/tilt.npy",
        "variable/v2/*.py",
        "variable/v2/LightFit.blend",
        "variable/v2/colliders.json",
        "variable/v2/heights.json",
        "variable/v2/metric/*.stl",
        "variable/v2/leap/*",
        "variable/v2/metric.onnx",
        "variable/v2/profiles.json",
    ]:
        for f in P.glob(pattern):
            if f.is_file() and "__pycache__" not in f.parts:
                paths.add(f.relative_to(P))
    return sorted(paths)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--list", action="store_true")
    a.add_argument("--pack", type=Path)
    a.add_argument("--archive", type=Path)
    v = a.parse_args()
    fs = files()
    if v.list:
        print(len(fs), "files", sum((P / f).stat().st_size for f in fs), "bytes")
        return
    if v.pack:
        temp = v.pack.with_suffix(".tmp")
        with tarfile.open(temp, "w:gz", compresslevel=3, dereference=True) as tar:
            for f in fs:
                tar.add(P / f, arcname=str(f), recursive=False)
        temp.replace(v.pack)
        return
    subprocess.run(
        SSH
        + [
            f"set -e; hostname; nvidia-smi --query-gpu=name --format=csv,noheader | grep -F 5090; mkdir -p ~/{REMOTE}"
        ],
        check=True,
    )
    if v.archive:
        digest=hashlib.sha256(v.archive.read_bytes()).hexdigest()
        remote=f'~/{REMOTE}/payload-{digest}.tgz'
        n=int(subprocess.check_output(SSH+[f'test ! -f {remote} && echo 0 || stat -c %s {remote}'],text=True).strip())
        with v.archive.open("rb") as inp:
            inp.seek(n)
            if n<v.archive.stat().st_size:subprocess.run(SSH+[f'cat >> {remote}'],stdin=inp,check=True)
        subprocess.run(SSH+[f'set -e; cd ~/{REMOTE}; echo "{digest}  payload-{digest}.tgz" | sha256sum -c -; tar -xzf payload-{digest}.tgz'],check=True)
    else:
        copy_files(fs)
    command = f"cd ~/{REMOTE} && mkdir -p experiment && (nohup bash perception3/start_experiment.sh >> experiment/worker.log 2>&1 </dev/null & echo $!)"
    subprocess.run(SSH + [command], check=True)


def copy_files(fs):
    with tempfile.NamedTemporaryFile("w") as f:
        f.write("\n".join(map(str, fs)) + "\n")
        f.flush()
        subprocess.run(
            [
                "rsync",
                "-rt",
                "--files-from=" + f.name,
                "-e",
                "ssh -o BatchMode=yes -o ConnectTimeout=15",
                str(P) + "/",
                f"{HOST}:{REMOTE}/",
            ],
            check=True,
        )


if __name__ == "__main__":
    try:main()
    except subprocess.CalledProcessError as exc:sys.exit(exc.returncode)
