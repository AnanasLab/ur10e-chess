"""One output-only UR RTDE v2 recipe. All kinematic fields share a timestamp."""
import contextlib
import struct
import time

import numpy as np


FIELDS = (b"timestamp,actual_q,actual_qd,actual_TCP_pose,tcp_offset,"
          b"robot_mode,robot_status_bits,safety_status_bits")
TYPES = b"DOUBLE,VECTOR6D,VECTOR6D,VECTOR6D,VECTOR6D,INT32,UINT32,UINT32"
DATA = struct.Struct(">B25diII")
HEADER = struct.Struct(">Hc")
MAX_GAP = 0.35


def _read(stream):
    header = stream.read(HEADER.size)
    if len(header) != HEADER.size:
        raise ConnectionError("RTDE disconnected")
    size, kind = HEADER.unpack(header)
    if size < HEADER.size:
        raise ValueError("Invalid RTDE packet size")
    payload = stream.read(size - HEADER.size)
    if len(payload) != size - HEADER.size:
        raise ConnectionError("Truncated RTDE packet")
    if kind == b"M":
        raise RuntimeError(f"RTDE controller message {payload!r}")
    return kind, payload


@contextlib.contextmanager
def outputs(connect):
    with connect(30004) as sock, sock.makefile("rb") as stream:
        def request(kind, payload=b""):
            sock.sendall(HEADER.pack(HEADER.size + len(payload), kind) + payload)
            code, reply = _read(stream)
            if code != kind:
                raise RuntimeError(f"Unexpected RTDE reply {code!r} to {kind!r}")
            return reply

        if request(b"V", struct.pack(">H", 2)) != b"\x01":
            raise RuntimeError("RTDE v2 unavailable")
        recipe = request(b"O", struct.pack(">d", 50.) + FIELDS)
        if not recipe or not recipe[0] or recipe[1:] != TYPES:
            raise RuntimeError(f"RTDE output recipe unavailable {recipe!r}")
        if request(b"S") != b"\x01":
            raise RuntimeError("RTDE output stream unavailable")
        sock.settimeout(MAX_GAP)
        yield Samples(stream, recipe[0])


class Samples:
    def __init__(self, stream, recipe):
        self.stream, self.recipe = stream, recipe

    def after(self, status):
        # The primary interface supplies program messages and status only.
        # For a completion message we must not return a queued *older* pose.
        deadline = time.monotonic() + MAX_GAP
        while time.monotonic() < deadline:
            kind, payload = _read(self.stream)
            if kind != b"U" or len(payload) != DATA.size or payload[0] != self.recipe:
                raise ValueError("Invalid RTDE output sample")
            values = DATA.unpack(payload)
            sample = np.asarray(values[1:26])
            if not np.isfinite(sample).all():
                raise ValueError("nonfinite telemetry")
            us = round(sample[0] * 1_000_000)
            if us < status["us"]:
                continue
            if us - status["us"] >= MAX_GAP * 1_000_000:
                raise TimeoutError("RTDE and controller timestamps disagree")
            mode, robot, safety = values[-3:]
            q, v, tcp, offset = sample[1:].reshape(4, 6)
            return dict(q=q, v=v, tcp=tcp, offset=offset, us=us,
                        source="rtde", status_us=status["us"],
                        running=status["running"] or bool(robot & 2),
                        normal=status["normal"] and mode == 7 and bool(robot & 1)
                        and bool(safety & 1))
        raise TimeoutError("No current RTDE telemetry")
