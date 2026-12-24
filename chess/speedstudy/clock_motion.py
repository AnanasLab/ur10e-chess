"""Generate the controller-side clock stroke. All positions lie on the audited line."""

import json
import math
from pathlib import Path
import numpy as np

DESCENT = 0.050
RETRACT = 0.250
ACCEL = 0.60
FORCE = 6.0
READY = 0.025
DEPTH = (
    json.loads(Path(__file__).with_name("real_clock.json").read_text())[
        "below_midplane_mm"
    ]
    / 1000
)
STROKE = READY + DEPTH


def duration(length, speed):
    peak = min(speed, math.sqrt(ACCEL * length))
    return length / peak + peak / ACCEL


def timing(limit, length=STROKE):
    return duration(length, min(limit, DESCENT)) + duration(length, min(limit, RETRACT))


def script(e):
    a, b = np.asarray(e["start"]), np.asarray(e["goal"])
    length = np.linalg.norm(a[:3] - b[:3])
    if abs(length - STROKE) > 0.0001 or np.linalg.norm(a[3:] - b[3:]) > 1e-5:
        raise ValueError("Unexpected clock stroke")
    limit = min(e["speed"], RETRACT)
    if not 0 < limit <= RETRACT:
        raise ValueError("Invalid clock speed")
    # Only the child drives descent. The parent samples force every controller
    # cycle, takes motion ownership after killing the child, then brakes.
    prelude = f"""global clock_done = False
thread clock_down():
  movel(p{b.tolist()},a={ACCEL},v={min(limit,DESCENT)},r=0)
  global clock_done = True
  while True:
    sync()
  end
end"""
    body = f"""local f0 = get_tcp_force()
local peak = 0.0
local k = 0
down = run clock_down()
while not clock_done and peak < {FORCE} and k < 5000:
  sync()
  k = k + 1
  local f = get_tcp_force()
  local delta = norm([f[0]-f0[0],f[1]-f0[1],f[2]-f0[2]])
  if delta > peak:
    peak = delta
  end
end
kill down
stopl({ACCEL})
movel(p{a.tolist()},a={ACCEL},v={limit},r=0)
textmsg("@_SAMPLES:",k)
textmsg("@_LOADMN:",floor(1000*peak))"""
    return prelude, body
