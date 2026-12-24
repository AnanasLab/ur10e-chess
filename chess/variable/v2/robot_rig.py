"""Articulate the LightFit visual meshes in the coordinates of the calibrated arm."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MODEL = json.loads((ROOT / "arm_model.json").read_text())
HOME = np.array(json.loads((ROOT / "live/home.json").read_text())["q"])
HOME_CAMERA = np.array(json.loads((ROOT / "live/cameras.json").read_text())["wrist"]["T"])

ARM_MESHES = dict(base="base_link", shoulder="shoulder_link", upperarm="upper_arm_link",
                  forearm="forearm_link", wrist1="wrist_1_link", wrist2="wrist_2_link",
                  wrist3="wrist_3_link")


def owner(name):
    stem, _, suffix = name.partition(".")
    if stem in ARM_MESHES:
        return ARM_MESHES[stem]
    if name == "Flange spacer 26 mm":
        return "tool0"
    if stem.startswith("robotiq_arg2f_140_"):
        side = {"": "left", "001": "right"}[suffix]
        return side + "_" + stem.removeprefix("robotiq_arg2f_140_")
    if name in ("robotiq_arg2f_base_link", "left_inner_finger_pad", "right_inner_finger_pad"):
        return name
    raise ValueError(f"No calibrated body for visual mesh {name!r}")


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def placement(body):
    x, y, z, w = body["q"]
    k = skew([x, y, z])
    result = np.eye(4)
    result[:3, :3] += 2 * (w * k + k @ k)
    result[:3, 3] = body["p"]
    return result


JOINTS = [(b, placement(b), skew(b["axis"]) if "axis" in b else None)
          for b in MODEL["bodies"]]


def forward(q, pre=0, arm_only=False):
    frames = {None: np.eye(4)}
    for body, fixed, axis in JOINTS:
        frame = frames[body["parent"]] @ fixed
        if axis is not None:
            angle = q[body["index"]] if "index" in body else MODEL["pre_angles"][pre] * body["ratio"]
            frame[:3, :3] = frame[:3, :3] @ (np.eye(3) + np.sin(angle)*axis + (1-np.cos(angle))*(axis@axis))
        frames[body["name"]] = frame
        if arm_only and body["name"] == "tool0":
            break
    del frames[None]
    return frames


# The LightFit scene was authored at recorded home joints with the gripper at pre=0.
# Archived simulation deltas used the same arm joints with the gripper at pre=192.
BIND = forward(HOME)
SIM_HOME = forward(HOME, pre=192)
BIND_INV = {link: np.linalg.inv(T) for link, T in BIND.items()}
CAMERA_TO_TOOL = np.linalg.inv(HOME_CAMERA) @ BIND["tool0"]


def rotation_vector(R):
    axis = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]]) / 2
    sine = np.linalg.norm(axis)
    angle = np.arctan2(sine, np.clip((np.trace(R)-1)/2, -1, 1))
    if sine > 1e-7 or angle < 1e-7:
        return axis * (angle/sine if sine else 1.)
    _, vectors = np.linalg.eigh((R+R.T)/2)
    return angle * vectors[:, -1]


def solve_camera(camera):
    if np.allclose(camera, HOME_CAMERA, atol=1e-10, rtol=0):
        return BIND
    goal = camera @ CAMERA_TO_TOOL
    links = [b for b, _, _ in JOINTS if "index" in b]
    limits = np.array([b["limits"] for b in links])
    for offset in (0., np.pi, -np.pi):
        q = HOME.copy()
        q[-1] += offset
        for _ in range(80):
            frames = forward(q, arm_only=True)
            tip = frames["tool0"]
            error = np.r_[goal[:3,3]-tip[:3,3], rotation_vector(goal[:3,:3] @ tip[:3,:3].T)]
            if np.linalg.norm(error) < 1e-7:
                q = HOME + (q-HOME+np.pi) % (2*np.pi) - np.pi
                if np.all((limits[:,0] <= q) & (q <= limits[:,1])):
                    return forward(q)
                break
            pivots = np.array([frames[b["name"]][:3,3] for b in links])
            axes = np.array([frames[b["name"]][:3,:3] @ b["axis"] for b in links])
            jac = np.vstack((np.cross(axes, tip[:3,3]-pivots).T, axes.T))
            dq = np.linalg.solve(jac.T @ jac + 1e-5*np.eye(6), jac.T @ error)
            q += dq / max(1., np.max(np.abs(dq))/.25)
    raise ValueError("No joint solution for synthetic wrist camera pose")


def mesh_deltas(job):
    if job.get("link_world"):
        current = job["link_world"]
    elif job.get("link_delta"):
        current = {k: np.asarray(job["link_delta"][k]) @ SIM_HOME[k] for k in BIND}
    else:
        wrist = job.get("T_world_wrist")
        if wrist is None:
            wrist = job["T_world_cam"] if job.get("camera", "wrist") == "wrist" else HOME_CAMERA
        current = solve_camera(np.asarray(wrist))
    return {link: current[link] @ BIND_INV[link] for link in BIND}
