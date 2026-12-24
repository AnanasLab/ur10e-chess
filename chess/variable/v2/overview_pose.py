"""Board-aligned wrist observations, in metres in the robot base frame."""
import numpy as np
from scipy.spatial.transform import Rotation
import arm


def candidates(board, camera, current_camera, clear_height=552, margin=30):
    """Fit the complete board above the finger silhouettes in rectified pixels."""
    K = np.asarray(camera["K"])
    width, height = camera["size"]
    bottom = min(height, clear_height)
    poses = []
    for quarter in range(4):
        rotation = Rotation.from_euler("z", quarter * 90, degrees=True).as_matrix()
        axes = rotation @ np.diag([1., -1., -1.])
        span = np.abs(axes[:2, :2].T) @ [0.4325, 0.420]
        focal = np.diag(K)[:2]
        distance = max(focal * span / (np.array([width, bottom]) - 2 * margin))
        # Leave room for parallax of the tallest back-rank pieces.
        distance = max(distance, 0.505)
        centre = np.array([(width - 1) / 2, (bottom - 1) / 2])
        offset = (K[:2, 2] - centre) * distance / focal
        local = np.eye(4)
        local[:3, :3] = axes
        local[:3, 3] = axes @ [*offset, -distance]
        target = board @ local
        turn = Rotation.from_matrix(current_camera[:3, :3].T @ target[:3, :3]).magnitude()
        poses.append((turn, target))
    return [target for _, target in sorted(poses, key=lambda item: item[0])]


def solve(robot, board, camera, seed, gap=0.025):
    """Return a collision-free observation endpoint in the supplied scene."""
    mount = np.asarray(camera["T_parent_optical"])
    robot.reset_joints(seed, gap)
    current = robot.T_world_tool @ mount
    base = robot.m.body("base_link").id
    robot_geoms = robot.m.body_rootid[robot.m.geom_bodyid] == base
    pad = [arm.CENTER, 0, np.interp(gap, arm.GAPS, arm.ZOFF)]
    for target in candidates(board, camera, current):
        tool = target @ np.linalg.inv(mount)
        rotation = tool[:3, :3]
        try:
            joints = robot._ik(tool[:3, 3] + rotation @ pad, rotation, gap, seed)
        except ValueError:
            continue
        robot.reset_joints(joints, gap)
        if not robot_geoms[robot.d.contact.geom].any():
            return joints, robot.T_world_tool @ mount
    robot.reset_joints(seed, gap)
    raise ValueError("No reachable aligned overview in this scene")
