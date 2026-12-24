"""Common perception and target geometry for the robot and MuJoCo."""
import numpy as np
from data import tf
from scenes import cams, pose
from measure import board, stereo_rocker, ray, PITCH
import overview_pose


def search(model, frames):
    wide = model.detect([im for _, im in frames], [
        tf.square_crop([[0, 0], [im.shape[1]-1, im.shape[0]-1]], 768, 0)
        for _, im in frames])
    B = board([(cam, im, det) for (cam, im), det in zip(frames, wide, strict=True)])
    return B, stereo_rocker(frames, wide, B), wide


def targets(B, current, kind, xy=None):
    if kind == "knight":
        local = np.linalg.solve(B, current)
        angle = np.arctan2(local[1, 0], local[0, 0])
        return [B @ pose(*xy, 0, angle + off) @ pose(0., 0., .371)
                @ np.diag([1., -1., -1., 1.])
                for off in (0., np.pi/2, -np.pi/2, np.pi)]
    options = overview_pose.candidates(B, cams["wrist"], current)
    if kind == "overview":
        return options
    if kind == "alternate":
        return [t for t in options if
                np.linalg.norm(t[:3, :3] - current[:3, :3]) > .4 or
                np.linalg.norm(t[:3, 3] - current[:3, 3]) > .035]
    raise ValueError(kind)


def knight_measurement(model, cam, image, B, xy):
    readings = model.knight(image, cam, B, xy)
    if not readings:
        raise ValueError("knight not visible at pregrasp")
    def base(o):
        return ray(cam, [o["points"][0]], B)[0, :2]
    best = min(readings, key=lambda o: np.linalg.norm(base(o) - xy))
    pos = base(best)
    if np.max(abs(pos - xy) / PITCH) >= .5:
        raise ValueError("different knight in pregrasp")
    # The overview anchors the calibrated crop. Only the measured base from
    # the close view sets the pick point. The axis has period pi.
    axis = model.knight_axis(image, cam, B, xy)
    return dict(x=float(pos[0]), y=float(pos[1]), yaw=float(axis))


def clock_landmarks(model, frames, wide, B):
    """Same clock head as Engine.observe, without processing 32 men while waiting."""
    from measure import clock
    measurements = []
    for (cam, im), det in zip(frames, wide, strict=True):
        hits = model.refine(im, [o for o in det if o["name"] == "clock"])
        valid = [o for o in hits if o["quality"][2] >= .5]
        if valid:
            obj = max(valid, key=lambda o: o["score"])
            measurements.append((cam, obj["points"], obj["state"]))
    return dict(clock(measurements, B), clock_method="landmarks")
