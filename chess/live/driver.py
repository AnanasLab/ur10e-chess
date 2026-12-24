import socket, struct, time, uuid, re, sys
import numpy as np
from basketball_policy.vision import check

import flow
from rtde_state import outputs, MAX_GAP
from speed import TCP_LIMIT, COMMAND_SPEED, ACCELERATION, JOINT_LIMIT


def check_speed(prev, r):
    dt = (r["us"] - prev["us"]) * 1e-6
    check(0 < dt < MAX_GAP, "telemetry gap")
    speed = np.linalg.norm(r["tcp"][:3] - prev["tcp"][:3]) / dt
    check(speed <= TCP_LIMIT + 1e-10, f"TCP speed {speed:.5f} m/s exceeds {TCP_LIMIT}")


from basketball_policy.limits import GRASP_REGISTER, JAW_CALIBRATION

HOST = __import__("os").environ.get("UR10E_HOST", "ur10e.invalid")


def connect(p):
    return socket.create_connection((HOST, p), 1)


def dash(cmd):
    with connect(29999) as s, s.makefile("rb") as f:
        f.readline()
        s.sendall((cmd + "\n").encode())
        return f.readline().decode().strip().lower()


def ready():
    for cmd, expected in [
        ("running", "program running: false"),
        ("is in remote control", "true"),
        ("robotmode", "robotmode: running"),
        ("safetystatus", "safetystatus: normal"),
    ]:
        a = dash(cmd)
        check(a == expected, cmd + " " + a)


class ControllerMessage(str):
    pass


def packet(f):
    n, k = struct.unpack(">IB", f.read(5))
    check(5 <= n <= 1000000, "UR packet")
    d = f.read(n - 5)
    check(len(d) == n - 5, "UR disconnected")
    if k == 20:
        msg = ControllerMessage(d[10:].decode(errors="replace").strip("\0\n "))
        msg.us = struct.unpack_from(">Q", d)[0]
        return msg
    if k != 16:
        return ""
    p = {}
    while d:
        n, k = struct.unpack_from(">IB", d)
        check(5 <= n <= len(d), "UR subpacket")
        p[k] = d[5:n]
        d = d[n:]
    # Primary joint and Cartesian subpackets can come from different cycles.
    # Only use the program/status flags and controller time from this channel.
    m = p[0]
    return dict(
        us=struct.unpack_from(">Q", m)[0],
        running=bool(m[13]),
        normal=list(m[8:13]) == [1, 1, 1, 0, 0] and m[14] == 0 and m[15] == 7,
    )


def state(idle=True):
    with outputs(connect) as samples:
        return read_state(samples, idle)


def read_state(samples, idle=True):
    with connect(30012) as s, s.makefile("rb") as f:
        while True:
            r = packet(f)
            if not isinstance(r, dict):
                continue
            r = samples.after(r)
            if idle:
                check(r["normal"], "Контроллер вышел из штатного режима")
                check(not r["running"], "На контроллере уже выполняется программа")
                check(max(abs(r["v"])) <= JOINT_LIMIT, "joint speed")
            return r


from basketball_policy.model import fk, pose, error


def verify(r, q, offset, tol=0.002):
    if q is not None:
        check(max(abs(r["q"] - q)) < tol, "measured joints differ from target")
    check(max(abs(r["offset"] - offset)) < 1e-5, "TCP offset changed")
    e = error(pose(r["tcp"]), fk(r["q"])[0] @ pose(offset))
    if np.linalg.norm(e) < 0.001:
        return
    raise ValueError(f"FK mismatch: {1000*np.linalg.norm(e[:3]):.3f} mm, "
                     f"{1000*np.linalg.norm(e[3:]):.3f} mrad")


class Driver:
    def __init__(self, home, watch, log):
        self.offset = np.array(home["offset"])
        self.watch = watch
        self.log = log

    def command(self, q, body, edge=None, prelude=""):
        with outputs(connect) as samples:
            return self._command(samples, q, body, edge, prelude)

    def _command(self, samples, q, body, edge, prelude):
        before = read_state(samples)
        verify(before, None, self.offset)
        self.watch()
        tag = "BB" + uuid.uuid4().hex[:10]
        guard = " and ".join(
            f"norm(q[{i}] - ({v:.12f})) < 0.002" for i, v in enumerate(q)
        )
        script = (
            "def ball_step():\n"
            + "".join(
                "  " + line.replace("@", tag) + "\n" for line in prelude.splitlines()
            )
            + "  local q = get_actual_joint_positions()\n  if "
            + guard
            + ":\n"
        )
        script += "".join(
            "    " + s + "\n" for s in body.replace("@", tag).splitlines()
        )
        script += f'    textmsg("{tag}_DONE")\n  else:\n    textmsg("{tag}_REJECT")\n  end\nend\n'
        replies = {}
        done = False
        prev = None
        with connect(30011) as s, s.makefile("rb") as f, connect(30002) as tx:
            try:
                tx.sendall(script.encode("ascii"))
                deadline = time.monotonic() + 12 + (edge["seconds"] * 3 if edge else 0)
                while time.monotonic() < deadline:
                    r = packet(f)
                    self.watch()
                    if isinstance(r, str):
                        if tag in r:
                            check(
                                "_REJECT" not in r and "_FAIL" not in r,
                                f"{r} {replies}",
                            )
                            if "_DONE" in r:
                                done = True
                            m = re.search(tag + r"_(\w+):\s*(-?\d+)", r)
                            if m:
                                if m[1] == "GO":
                                    self.log("close_command", us=r.us)
                                elif m[1] == "LOAD":
                                    v, current = divmod(int(m[2]), 1000)
                                    pos, obj = divmod(v, 10)
                                    self.log(
                                        "load", us=r.us, POS=pos, OBJ=obj, COU=current
                                    )
                                elif m[1] == "AMP":
                                    pos, raw = divmod(int(m[2]), 10000)
                                    self.log("motor", us=r.us, POS=pos, COU=raw)
                                elif m[1] == "SAMPLE":
                                    self.log(
                                        "jaw_sample",
                                        POS=int(m[2]),
                                        estimated_gap_mm=float(
                                            np.interp(int(m[2]), *zip(*JAW_CALIBRATION))
                                        ),
                                    )
                                else:
                                    replies[m[1]] = int(m[2])
                        continue
                    r = samples.after(r)
                    self.log("telemetry", **r)
                    check(
                        r["normal"] and max(abs(r["v"])) <= JOINT_LIMIT,
                        "UR state or joint speed",
                    )
                    if prev is not None:
                        check_speed(prev, r)
                    prev = r
                    if edge:
                        if edge["phase"] == "joint_return":
                            a, b, point = edge["q"][0], edge["q"][-1], r["q"]
                        else:
                            a, b, point = (
                                edge["start"][:3],
                                edge["goal"][:3],
                                r["tcp"][:3],
                            )
                        v = b - a
                        t = np.clip((point - a) @ v / max(v @ v, 1e-12), 0, 1)
                        gap = (
                            flow.distance(edge["xyz"], point)
                            if "dt" in edge
                            else np.linalg.norm(point - a - v * t)
                        )
                        check(gap < 0.003, f"trajectory tracking {1000*gap:.2f} mm")
                        qs = edge["q"]
                        check(
                            np.min(np.max(abs(qs - r["q"]), axis=1)) < 0.015,
                            "joint branch",
                        )
                        verify(r, None, self.offset)
                    else:
                        verify(r, q, self.offset)
                    # A zero-blend move returns before the tagged DONE message.
                    # Use its completion and the measured endpoint. Differentiated
                    # encoder noise is not a second completion signal.
                    if done and not r["running"]:
                        verify(r, edge["q"][-1] if edge else q, self.offset)
                        if edge:
                            target = edge.get("return_to", edge["goal"])
                            check(
                                np.linalg.norm(error(pose(target), pose(r["tcp"])))
                                < 0.002,
                                "endpoint",
                            )
                        return replies
                raise TimeoutError("controller acknowledgement")
            except BaseException:
                try:
                    status = dash("stop")
                except Exception as stop_error:
                    status = f"stop unconfirmed: {stop_error}"
                print("Dashboard stop:", status, file=sys.stderr, flush=True)
                try:
                    self.log("stop", status=status)
                except Exception:
                    pass
                raise

    def move(self, e, holding=None):
        speed = e["speed"]
        if e["phase"] == "joint_return":
            check(
                0 < speed <= JOINT_LIMIT and 0 < e["accel"] <= 0.45,
                "joint return profile",
            )
            self.command(
                e["q"][0],
                f"movej({e['q'][-1].tolist()},a={e['accel']},v={speed:.10f},t=0,r=0)",
                e,
            )
            return
        check(0 < speed <= COMMAND_SPEED, "invalid segment speed")
        check(0 < e["accel"] <= ACCELERATION, "invalid acceleration")
        if "dt" in e:
            prelude, body = (
                flow.monitored(e, *holding) if holding else ("", flow.script(e))
            )
            self.command(e["q"][0], body, e, prelude=flow.SERVO+"\n"+prelude)
            return
        self.command(
            e["q"][0],
            f"movel(p{e['goal'].tolist()},a={e['accel']},v={speed:.10f},t=0,r=0)",
            e,
        )
