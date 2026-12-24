from trial import *
from view import pair, observe, improved
import base64, game as history, cv2


class Render:
    def __init__(self):
        self.p = subprocess.Popen(
            [
                "ssh",
                "-T",
                "robot-lab",
                "cd /tmp/chess_vision_1210/variable; python3 -u render_server.py",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def get(self, tag, sim):
        for j in jobs(tag, sim.items(), float(sim.tilt[0])):
            print(dump(j), file=self.p.stdin, flush=True)
            data = base64.b64decode(self.p.stdout.readline())
            if not data:
                raise RuntimeError("render disconnected")
            (W / Path(j["output"]).name).write_bytes(data)
        return pair(tag)


def main(name, variant):
    cv2.setNumThreads(3)
    link = Link()
    camera = Render()
    b = chess.Board()
    reserved = []
    sim = Sim(dict(pieces=initial(), stock=[]), True)
    with (D / (name + ".jsonl")).open("w") as f:
        for i, move in enumerate(moves + [None]):
            tag = f"{name}{i:02}"
            r = dict(i=i, san=b.san(move) if move else "end")
            try:
                t = time.monotonic()
                ims = camera.get(tag, sim)
                r["render_s"] = time.monotonic() - t
                t = time.monotonic()
                d = observe(ims, reserved)
                r["live"] = diff(b, d)
                if variant != "live":
                    d = improved(ims, d, variant)
                r.update(
                    vision_s=time.monotonic() - t,
                    vision=diff(b, d),
                    turn=d["white_turn"] == b.turn,
                )
                (W / (tag + ".json")).write_text(dump(d))
                if not r["turn"]:
                    raise ValueError("clock turn")
                observed = pr.position(d)
                if move is None:
                    break
                if move not in observed.legal_moves:
                    raise ValueError("recorded move illegal on perceived board")
                t = time.monotonic()
                actions, plans = pr.plan_actions(link, observed, move, d)
                r["plan_s"] = time.monotonic() - t
                (W / (tag + ".plan")).write_text(dump(plans))
                r.update(assess(sim, plans, b, move))
                np.save(W / (tag + ".npy"), sim.trace)
                if not r["ok"]:
                    raise ValueError("physical result differs")
                for _, seen, s, dst, z in actions:
                    history.remember(reserved, seen, s, dst, z)
                b.push(move)
            except Exception as ex:
                r["error"] = str(ex)
                traceback.print_exc()
                break
            finally:
                print(dump(r), file=f, flush=True)
                print(dump({k: v for k, v in r.items() if k != "pieces"}), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
