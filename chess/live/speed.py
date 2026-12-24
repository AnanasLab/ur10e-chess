import math, os
try:
    from . import clock_motion
except ImportError:
    import clock_motion

def speed_cm_s(value):
    """CLI and station use cm/s. The planner and telemetry use SI units."""
    speed = float(value)
    if not 0 < speed <= 40:
        raise ValueError("Скорость TCP должна быть больше 0 и не выше 40 см/с")
    return speed


PROFILE = os.environ.get("CHESS_PROFILE", "standard")
if PROFILE not in ("standard","moderate"):
    raise ValueError("Unknown chess motion profile")
MODERATE = PROFILE == "moderate"
TCP_LIMIT = speed_cm_s(os.environ.get("CHESS_SPEED_CM_S", 40 if MODERATE else 30)) / 100
# Leave the same tracking margin between the reference and the measured limit.
COMMAND_SPEED = TCP_LIMIT * 0.94
JOINT_LIMIT = math.radians(50)
ACCELERATION = 1.0 if MODERATE else 0.60


def profile(e):
    import numpy as np

    # Cartesian lengths and joint gradients sampled along the actual IK branch.
    ds = np.linalg.norm(e["goal"][:3] - e["start"][:3])
    slope = e.pop("slope")
    pressing = e["phase"] == "press"
    v, a = ((min(COMMAND_SPEED, clock_motion.RETRACT), clock_motion.ACCEL) if pressing
            else (COMMAND_SPEED, ACCELERATION))
    e["speed"] = min(v, 0.85 * JOINT_LIMIT / max(slope, 1e-8))
    e["accel"] = a
    peak = min(e["speed"], math.sqrt(a * ds))
    e["seconds"] = ds / peak + peak / a
    if pressing:
        e["seconds"] = clock_motion.timing(e["speed"], ds)
        clock_motion.script(e)
    e["peak_tcp"] = peak
    e["peak_joint_deg"] = math.degrees(slope * peak)
    return e
