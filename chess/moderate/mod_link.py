from common import *
import subprocess, play_real as pr


class Link:
    def __init__(self):
        self.p = subprocess.Popen(
            [
                "ssh",
                "-T",
                "robot-lab",
                "cd ~/basketball; source env.sh; export PYTHONPATH=$PWD:$PYTHONPATH; cd /tmp/chess-moderate-test; export CHESS_PROFILE=moderate; exec ~/ruka/venv/bin/python -u offline.py",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def request(self, op, **kw):
        assert op == "plan"
        print(dump(kw), file=self.p.stdin, flush=True)
        r = json.loads(self.p.stdout.readline())
        if "rejected" in r:
            raise pr.PlanRejected(r["rejected"])
        return r


def load(path):
    d = json.loads(path.read_text())
    for k in ["B", "C", "point"]:
        d[k] = np.array(d[k])
    return d
