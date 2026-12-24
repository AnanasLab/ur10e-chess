"""Press the rocker physically from each stop and verify it stays after release."""

from assets import *
import mujoco as mj


def test():
    C = np.asarray(json.loads((DIR.parent / "layout.json").read_text())["clock"])
    for side in (-1, 1):
        root = ET.fromstring('<mujoco><option timestep=".001"/></mujoco>')
        add_clock(root, C)
        p = ET.SubElement(node(root, "worldbody"), "body", mocap="true")
        ET.SubElement(p, "geom", type="sphere", size=".004")
        m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        d = mj.MjData(m)
        d.qpos[0] = -side * CLOCK_ANGLE

        def step(z):
            d.mocap_pos[0] = (C @ [side * CLOCK_PRESS[0], CLOCK_PRESS[1], z, 1])[:3]
            mj.mj_step(m, d)

        for i in range(1500):
            step(0.070)
        before = d.qpos[0]
        assert before * side < -0.065 and not d.ncon, (before, d.ncon)
        for z in np.r_[np.linspace(0.070, 0.048, 700), np.linspace(0.048, 0.070, 700)]:
            step(z)
        for i in range(1500):
            step(0.070)
        after = d.qpos[0]
        print("press", side, before, after, d.ncon)
        assert after * side > 0.065 and not d.ncon


def drop():
    B = np.asarray(json.loads((DIR.parent / "layout.json").read_text())["board"])
    root = ET.fromstring(
        '<mujoco><option timestep=".001" cone="elliptic" impratio="10"/></mujoco>'
    )
    add_board(root, B)
    targets = {}
    for i, k in enumerate(HEIGHT):
        T = np.eye(4)
        T[:3, 3] = [(i - 2.5) * 0.053, 0, 0.002]
        targets[k] = T[:2, 3].copy()
        add_piece(root, k, k, B @ T)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(m)
    mj.mj_step(m, d, nstep=2000)
    for k, target in targets.items():
        b = d.body(k)
        tilt = np.degrees(
            np.arccos(np.clip(B[:3, 2] @ b.xmat.reshape(3, 3)[:, 2], -1, 1))
        )
        xyz = (np.linalg.inv(B) @ np.r_[b.xpos, 1])[:3]
        drift = np.linalg.norm(xyz[:2] - target)
        print(
            k,
            "drift mm, height mm, tilt deg",
            np.round([1000 * drift, 1000 * xyz[2], tilt], 4),
        )
        assert drift < 0.001 and abs(xyz[2]) < 0.0002 and tilt < 1.0


if __name__ == "__main__":
    test()
    drop()
