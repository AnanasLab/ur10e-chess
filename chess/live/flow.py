"""One timed joint reference per uninterrupted movement. SI units."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

try:
    from .speed import COMMAND_SPEED, ACCELERATION, JOINT_LIMIT
except ImportError:
    from speed import COMMAND_SPEED, ACCELERATION, JOINT_LIMIT

DT = 0.008
SETTLE = 0.096
SIGMA = 0.065 if ACCELERATION > 0.60 else 0.050


def reference(edges):
    # Forward/backward speed envelope on the IK polyline. A finite corner
    # velocity survives filtering. Only the two physical endpoints stop.
    q = np.vstack([edges[0]["q"][:1]] + [e["q"][1:] for e in edges])
    ds = np.concatenate(
        [np.linalg.norm(np.diff(e["xyz"], axis=0), axis=1) for e in edges]
    )
    if np.any(ds <= 0):
        raise ValueError("degenerate path")
    slope = np.max(abs(np.diff(q, axis=0)), axis=1) / ds
    cap = np.minimum(COMMAND_SPEED, 0.83 * JOINT_LIMIT / np.maximum(slope, 1e-8))
    speed = np.minimum(np.r_[0, cap], np.r_[cap, 0])
    corners = np.cumsum([len(e["q"]) - 1 for e in edges])[:-1]
    speed[corners] = np.minimum(speed[corners], 0.030)
    for v, h in ((speed, ds), (speed[::-1], ds[::-1])):
        for i, d in enumerate(h):
            v[i + 1] = min(v[i + 1], np.sqrt(v[i] ** 2 + 2 * (0.975 * ACCELERATION) * d))
    if np.any(speed[1:] + speed[:-1] == 0):
        raise ValueError("path needs an interior IK sample")
    t = np.r_[0, np.cumsum(2 * ds / (speed[1:] + speed[:-1]))]
    pad = int(np.ceil(3 * SIGMA / DT)) + 2
    grid = np.arange(-pad, int(np.ceil(t[-1] / DT)) + pad + 1) * DT
    # Interpolate each leg separately, then round the entire time history.
    raw = np.empty((len(grid), 6))
    bounds = np.r_[0, corners, len(q) - 1]
    for i, j in zip(bounds, bounds[1:]):
        mask = (grid >= t[i]) & (grid < t[j])
        raw[mask] = CubicSpline(
            t[i : j + 1],
            q[i : j + 1],
            axis=0,
            bc_type=(
                (1, np.zeros(6)) if i == 0 else "not-a-knot",
                (1, np.zeros(6)) if j == len(q) - 1 else "not-a-knot",
            ),
        )(grid[mask])
    raw[grid < 0] = q[0]
    raw[grid >= t[-1]] = q[-1]
    curve = gaussian_filter1d(raw, SIGMA / DT, axis=0, mode="nearest", truncate=3.0)
    curve[[0, -1]] = q[[0, -1]]
    return curve, t[corners] / DT + pad


def join(planner, edges, phase):
    for e in edges:
        e["xyz"] = np.array([planner.tcp(q)[:3, 3] for q in e["q"]])
    raw, corners = reference(edges)
    spline = CubicSpline(np.arange(len(raw)), raw, bc_type="clamped")
    count = len(raw) - 1
    for _ in range(5):
        q = spline(np.linspace(0, len(raw) - 1, count + 1))
        xyz = np.array([planner.tcp(v)[:3, 3] for v in q])
        speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / DT
        acc = np.linalg.norm(np.diff(xyz, n=2, axis=0), axis=1) / DT**2
        joint = np.max(abs(np.diff(q, axis=0))) / DT
        ratio = max(
            speed.max() / COMMAND_SPEED,
            np.sqrt(acc.max() / ACCELERATION),
            joint / (0.90 * JOINT_LIMIT),
        )
        if ratio <= 1:
            break
        count = int(np.ceil(count * ratio * 1.001))
    else:
        raise ValueError("cannot time trajectory")
    planner.pre = edges[0]["pre"]
    if any(e["pre"] != planner.pre for e in edges):
        raise ValueError("jaw change inside curve")
    clear = min(planner.sample(v, phase) for v in q)
    return dict(
        phase=phase,
        via=[e["phase"] for e in edges],
        pre=planner.pre,
        start=edges[0]["start"],
        goal=edges[-1]["goal"],
        q=q,
        xyz=xyz,
        dt=DT,
        seconds=count * DT + SETTLE,
        clearance=clear,
        speed=COMMAND_SPEED,
        accel=ACCELERATION,
        peak_tcp=speed.max(),
        peak_accel=acc.max(),
        peak_joint_deg=np.degrees(joint),
        corner_speed=np.interp(
            corners * count / (len(raw) - 1), np.arange(count) + 0.5, speed
        ),
    )


def distance(xyz, p):
    a = xyz[:-1]
    v = xyz[1:] - a
    t = np.clip(
        np.sum((p - a) * v, axis=1) / np.maximum(np.sum(v * v, axis=1), 1e-18), 0, 1
    )
    return np.linalg.norm(p - a - v * t[:, None], axis=1).min()


# Four controller cycles per audited interval. Keep the interpolation
# inside the controller, independent of host and network scheduling.
SERVO = """global previous_sample = get_actual_joint_positions()
global sample_index = 0
global start_error = [0,0,0,0,0,0]
def follow_sample(nominal):
  local src = previous_sample
  global sample_index = sample_index + 1
  local weight = 0.0
  if sample_index < 32:
    local u = sample_index / 32.0
    weight = 1.0-u*u*u*(10.0+u*(-15.0+6.0*u))
  end
  local dest = nominal + start_error*weight
  local step = (dest-src)*0.25
  servoj(src+step,0,0,t=0.002,lookahead_time=0.08,gain=300)
  servoj(src+step*2,0,0,t=0.002,lookahead_time=0.08,gain=300)
  servoj(src+step*3,0,0,t=0.002,lookahead_time=0.08,gain=300)
  servoj(dest,0,0,t=0.002,lookahead_time=0.08,gain=300)
  global previous_sample = dest
end"""

def script(e):
    if e["dt"] != DT:
        raise ValueError("unexpected servo period")
    def target(q):
        return "follow_sample(["+",".join("%.10f"%v for v in q)+"])"
    lines=[target(v) for v in e["q"][1:]]
    lines.extend([lines[-1]]*round(SETTLE/DT))
    # Fade the measured initial tracking error with zero endpoint slopes.
    # Otherwise even a small allowed discrepancy becomes a step at launch.
    start="["+",".join("%.10f"%v for v in e["q"][0])+"]"
    return "global start_error = previous_sample - "+start+"\n"+"\n".join(lines)


def monitored(e, lo, hi):
    # The URCap socket runs in its own thread. Never block the servo loop
    # on a serial gripper request. A lost grasp ends this program.
    prelude = f"""thread monitor_load():
  while True:
    local pos = socket_get_var("POS","load")
    if pos < {lo} or pos > {hi} or socket_get_var("OBJ","load") != 2 or socket_get_var("FLT","load") != 0:
      textmsg("@_FAIL_LOAD")
      halt
    end
    sleep(0.05)
  end
end"""
    body = (
        """if not socket_open("127.0.0.1",63352,"load"):
  textmsg("@_FAIL_CONNECT")
  halt
end
observer = run monitor_load()
"""
        + script(e)
        + """
kill observer
socket_close("load")"""
    )
    return prelude, body
