"""Reconstruct the Sorbonne workcell. Distances in metres, UR Base frame."""

import json, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, mujoco as mj, chess, cv2
from scipy.spatial.transform import Rotation
import arm, assets as a

HERE = Path(__file__).resolve().parent
L = json.loads((HERE / "layout.json").read_text())
B, C, Q = map(np.array, (L["board"], L["clock"], L["q"]))
N = B[:3, 2]


def local(x, y, z, yaw=0):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    t[:3, 3] = x, y, z
    return t


def xy(s):
    i = chess.parse_square(s)
    return (np.array([i % 8, i // 8]) - 3.5) * a.PITCH


def world(T, p):
    return T[:3, :3] @ p + T[:3, 3]


def build(seed=0, fen=chess.STARTING_FEN, visual=False):
    root = ET.fromstring(
        '<mujoco><option timestep=".001" integrator="implicitfast" cone="elliptic" impratio="10" tolerance="1e-8" iterations="40"><flag sleep="enable"/></option><visual><global offwidth="1280" offheight="720"/><quality shadowsize="2048"/><headlight diffuse=".47 .47 .47" ambient=".36 .36 .36" specular=".12 .12 .12"/></visual></mujoco>'
    )
    arm.add_arm(root)
    root.find(".//geom[@name='working_surface']").set("rgba", ".23 .32 .37 1")
    a.add_board(root, B)
    a.add_clock(root, C)
    root.find(".//body[@name='rocker']").set("sleep", "never")
    if visual:
        import arm_visual

        arm_visual.add_visuals(root)
    w = root.find("worldbody")
    ET.SubElement(
        w,
        "light",
        pos=".35 -.5 1.3",
        castshadow="false",
        dir="-.25 -.18 -1",
        diffuse=".49 .49 .49",
        specular=".26 .26 .26",
    )
    cam = np.array(L["camera"]["T_parent_optical"]) @ np.diag([1, -1, -1, 1])
    ET.SubElement(
        w.find(".//body[@name='tool0']"),
        "camera",
        name="wrist",
        fovy="57.9",
        **a.pose(cam),
    )
    ET.SubElement(
        w,
        "camera",
        name="overview",
        pos=".10 -1.65 .68",
        xyaxes=".98 .19 0 -.13 .65 .75",
        fovy="48",
    )
    rng = np.random.default_rng(seed)
    pieces = {}
    for i, p in chess.Board(fen).piece_map().items():
        s = chess.square_name(i)
        name = "man_" + s
        pieces[name] = p.symbol()
        yaw = (1 if p.color else -1) * np.pi / 2
        if seed:
            yaw += rng.uniform(-0.6, 0.6)
        x, y = xy(s) + (rng.uniform(-0.002, 0.002, 2) if seed else 0)
        a.add_piece(root, name, p.symbol(), B @ local(x, y, 0.0001, yaw))
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(m)
    d.joint("clock_tilt").qpos[0] = a.CLOCK_ANGLE * (1 if chess.Board(fen).turn else -1)
    r = arm.Arm(m, d, N)
    r.reset_joints(Q, 0.025)
    return m, d, r, pieces


def snap(renderer, d, cam="wrist"):
    renderer.update_scene(d, camera=cam)
    return renderer.render().copy()


def save(path, rgb):
    if not cv2.imwrite(str(path), rgb[:, :, ::-1]):
        raise IOError(path)


if __name__ == "__main__":
    m, d, r, p = build()
    print(m.nv, d.ncon, r.xyz, d.cam_xpos)
    with mj.Renderer(m, 720, 1280) as v:
        for k in ["wrist", "overview"]:
            save(k + ".jpg", snap(v, d, k))
