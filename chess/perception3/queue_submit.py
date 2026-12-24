"""One local request for the approved GPU experiment, tolerant of an offline SSH endpoint."""

import argparse, datetime, fcntl, json, os, subprocess, sys, time
from pathlib import Path
from deploy import HOST, REMOTE, SSH

HERE = Path(__file__).resolve().parent


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(p, d):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2))
    tmp.replace(p)


def run(out, hours):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    f = out / "status.json"
    prior = json.loads(f.read_text()) if f.exists() else {}
    sent = prior.get("submitted_utc")
    start = time.time()
    deadline = start + hours * 3600
    if prior.get("stage") == "finished":
        return
    state = dict(
        pid=os.getpid(),
        started_utc=now(),
        deadline_to_submit_utc=datetime.datetime.fromtimestamp(
            deadline, datetime.timezone.utc
        ).isoformat(),
        host=HOST,
        stage="waiting_for_ssh",
        attempts=0,
    )
    if sent:
        state.update(submitted_utc=sent, stage="submitted")
    save(f, state)
    log = (out / "queue.log").open("a", buffering=1)

    def update(**kwargs):
        state.update(last_check_utc=now(), **kwargs)
        save(f, state)

    while not sent:
        if time.time() > deadline:
            update(stage="expired")
            return
        try:
            r = subprocess.run(SSH + ["hostname"], capture_output=True, text=True,errors="replace",timeout=50)
        except subprocess.TimeoutExpired:
            update(last_ssh="Timed out waiting for SSH");time.sleep(120);continue
        update(
            attempts=state["attempts"] + 1,
            last_ssh=(r.stderr or r.stdout).strip()[-350:],
        )
        print(now(), state["last_ssh"], file=log)
        if r.returncode:
            time.sleep(120)
            continue
        update(stage="submitting")
        r = subprocess.run(
            [
                sys.executable,
                str(HERE / "deploy.py"),
                "--archive",
                str(out / "payload.tar.gz"),
            ],
            stdout=log,
            stderr=log,
        )
        if r.returncode:
            if r.returncode==255:
                update(stage="waiting_for_ssh",returncode=255);time.sleep(20);continue
            update(stage="submission_failed", returncode=r.returncode)
            return
        sent = now()
        update(stage="submitted", submitted_utc=sent)
    # Keep the original videos and trained weights on the stand.
    while True:
        cmd = f"cd ~/{REMOTE}/experiment && if test -f production-outcome.txt; then cat production-outcome.txt; tail -c 1600 production.log; else cat outcome.txt; tail -c 1600 worker.log; fi"
        try:
            r = subprocess.run(SSH + [cmd], capture_output=True, text=True, errors="replace",timeout=50)
        except subprocess.TimeoutExpired:
            update(last_ssh="Timed out waiting for status");time.sleep(120);continue
        if r.returncode:
            update(last_ssh=r.stderr.strip()[-350:])
            time.sleep(120)
            continue
        lines = r.stdout.splitlines()
        if not lines:
            time.sleep(30)
            continue
        update(
            remote_outcome=lines[0], last_ssh="connected", latest_worker_output="\n".join(lines[1:])[-1600:]
        )
        if not lines[0].startswith("exit "):
            time.sleep(120)
            continue
        files = []
        for name in (
            "environment.json",
            "real.json",
            "real-heldout.json",
            "game6/result.json",
            "heldout.json",
        ):
            remote = subprocess.run(
                SSH + [f"cat ~/{REMOTE}/experiment/{name}"], capture_output=True
            )
            if remote.returncode == 0:
                dest = out / name
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(remote.stdout)
                files.append(name)
        update(
            stage="finished" if lines[0] == "exit 0" else "remote_failed", files=files
        )
        return


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--hours", type=float, default=12)
    a = p.parse_args()
    run(a.out, a.hours)
