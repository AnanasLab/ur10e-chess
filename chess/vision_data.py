"""Generate shuffled scenes with continuous yaw, jitter and independent lighting."""

import argparse, json, time
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2, numpy as np, mujoco as mj
import assets as a, vision as v
from scipy.spatial.transform import Rotation

L = json.loads((v.HERE / "layout.json").read_text())
B, C, T = map(np.array, (L["board"], L["clock"], L["camera"]["T"]))


def quad(M, x, y, z):
    p = np.array([[-x, -y, z, 1], [x, -y, z, 1], [x, y, z, 1], [-x, y, z, 1]])
    cam = p @ (np.linalg.inv(T) @ M).T
    return (cam[:, :2] / cam[:, 2:3] * 651 + [639.5, 359.5]).tolist()


def calibration():
    return dict(
        board=quad(B, *list(a.PITCH * 4), 0),
        clock=quad(C, 0.092, 0.046, 0.039),
        pitch=a.PITCH.tolist(),
    )


def build(base_light=False):
    root = ET.fromstring(
        '<mujoco><compiler angle="radian"/><visual><global offwidth="1280" offheight="720"/><quality offsamples="4" shadowsize="1024"/></visual><worldbody/></mujoco>'
    )
    if base_light:
        root.find("visual/quality").set("offsamples", "2")
    w = root.find("worldbody")
    ET.SubElement(
        w, "camera", name="eye", fovy="57.90", **a.pose(T @ np.diag([1, -1, -1, 1]))
    )
    ET.SubElement(
        w,
        "geom",
        type="box",
        size="1 1 .01",
        rgba=".35 .4 .43 1",
        **a.pose(B @ offset([0, 0, -0.041])),
    )
    ET.SubElement(
        w,
        "light",
        pos=".1 -.65 1.2" if base_light else ".35 -.5 1.3",
        dir="0 0 -1",
        diffuse=".32 .32 .32",
        specular=".35 .35 .35",
    )
    a.add_board(root, B)
    a.add_clock(root, C)
    syms = "PNBRQKpnbrqk" * 3
    for i, k in enumerate(syms):
        a.add_piece(root, f"p{i}", k, B)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return m, syms


def offset(x):
    t = np.eye(4)
    t[:3, 3] = x
    return t


def generate(path, seed, count, prefix, matched=False, base_light=False):
    path.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(seed)
    u = rng.uniform
    m, syms = build(base_light)
    d = mj.MjData(m)
    base = m.mat_rgba.copy()
    bq = Rotation.from_matrix(B[:3, :3])
    start = time.time()
    batch = []
    with mj.Renderer(m, 720, 1280) as renderer:
        for j in range(count):
            y = np.zeros((64, 6), np.float32)
            n = rng.integers(10, 37)
            squares = rng.permutation(64)
            ids = rng.permutation(len(syms))
            for t, i in enumerate(ids):
                k = syms[i]
                sq = squares[t]
                dx = u(-0.145, 0.145, 2)
                theta = u(-np.pi, np.pi)
                q = d.joint(f"p{i}_free").qpos
                q[:3] = (B @ np.r_[(v.XY[sq] + dx) * a.PITCH, 0 if t < n else -1, 1])[
                    :3
                ]
                q[3:] = np.roll((bq * Rotation.from_rotvec([0, 0, theta])).as_quat(), 1)
                if t < n:
                    y[sq] = [
                        v.SYMS.index(k),
                        *list(dx * 10),
                        np.cos(theta),
                        np.sin(theta),
                        a.BASE[k.lower()] / 0.03,
                    ]
            side = 2 if j % 5 == 4 else j % 2
            d.joint("clock_tilt").qpos[:] = (
                ([-1, 1, 0][side]) * a.CLOCK_ANGLE * u(0.94, 1.05)
            )
            m.cam_pos[0] = T[:3, 3] + u(-0.002, 0.002, 3)
            m.light_dir[0] = [*u(-0.35, 0.35, 2), -1]
            m.light_castshadow[0] = rng.random() < 0.45
            m.light_diffuse[0] = u(0.05, 0.55)
            m.light_specular[0] = u(0.05, 0.6)
            m.vis.headlight.diffuse[:] = u(0.28, 0.65)
            m.vis.headlight.ambient[:] = u(0.14, 0.37)
            m.mat_rgba[:] = base
            for key, lo, hi in [("ch_ebony", 0.55, 1.5), ("ch_ivory", 0.88, 1.08)]:
                idx = m.material(key).id
                m.mat_rgba[idx, :3] *= u(lo, hi)
            if matched:
                m.light_castshadow[0] = False
                m.light_dir[0] = [-0.25, -0.18, -1]
                m.light_diffuse[0] = 0.49
                m.light_specular[0] = 0.26
                m.vis.headlight.diffuse[:] = 0.47
                m.vis.headlight.ambient[:] = 0.36
                m.vis.headlight.specular[:] = 0.12
                m.mat_rgba[:] = base
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera="eye")
            rgb = renderer.render()
            if not matched and rng.random() < 0.65:
                rgb = cv2.GaussianBlur(rgb, (5, 5), u(0.32, 1.05))
            if j < 3:
                cv2.imwrite(str(path / f"{prefix}{j}.jpg"), rgb[:, :, ::-1])
            jpg = cv2.imencode(
                ".jpg", rgb[90:520, 380:950], [1, 100] if matched else [1, 96]
            )[1]
            batch.append((np.pad(jpg, (0, 240000 - len(jpg))), y, side))
            if len(batch) == 32 or j + 1 == count:
                np.savez_compressed(
                    path / f"{prefix}{seed}_{j:05}.npz",
                    **{
                        k: np.stack(z)
                        for k, z in zip(["jpg", "labels", "side"], zip(*batch))
                    },
                )
                batch.clear()
                print(j + 1, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--prefix", default="train")
    p.add_argument("--matched", action="store_true")
    p.add_argument("--base-light", action="store_true")
    args = p.parse_args()
    generate(**vars(args))
