"""Standalone MuJoCo contact model. The real controller is independent."""

from pathlib import Path
import numpy as np, xml.etree.ElementTree as ET, json, mujoco as mj

D = Path(__file__).parent / "leap"


def vec(x):
    return " ".join(map(str, x))


def build():
    import manifold3d as m
    from check_paddle import triangles, solid

    root = ET.fromstring(
        '<mujoco model="LEAP"><compiler angle="radian"/><option timestep=".001"/><asset/><worldbody><body name="clock"/></worldbody></mujoco>'
    )
    asset = root.find("asset")
    body = root.find("worldbody/body")
    paddle = ET.SubElement(body, "body", name="rocker", pos="0 .024 .03991")
    ET.SubElement(
        paddle,
        "inertial",
        mass=".035",
        pos="0 0 .006",
        diaginertia="4e-6 4.3e-5 4.5e-5",
    )
    ET.SubElement(
        paddle,
        "joint",
        name="clock_tilt",
        type="hinge",
        axis="0 1 0",
        range="-.0751 .0751",
        limited="true",
        damping=".00055",
        solreflimit=".004 1",
    )
    for name in ["housing", "lid", "key", "glass", "paddle"]:
        ET.SubElement(asset, "mesh", name=name, file=name + ".stl")

    def visual(parent, name, color, **kw):
        ET.SubElement(
            parent,
            "geom",
            type="mesh",
            mesh=name,
            rgba=color,
            contype="0",
            conaffinity="0",
            group="2",
            **kw
        )

    dark = ".22 .08 .09 1"
    light = ".96 .94 .86 1"
    for name in ["housing", "lid"]:
        visual(body, name, dark)
    visual(paddle, "paddle", light)
    a = np.arctan(0.52)
    for name, xs, y, z, color in [
        ("key", [-32, 0, 32], -17.5, 0.31, light),
        ("glass", [-27, 27], 0, -0.96, ".48 .48 .41 1"),
    ]:
        for x in xs:
            xyz = (
                np.array(
                    [
                        x,
                        -21 + y * np.cos(a) - z * np.sin(a),
                        28.08 + y * np.sin(a) + z * np.cos(a),
                    ]
                )
                * 0.001
            )
            visual(body, name, color, pos=vec(xyz), euler=vec([a, 0, 0]))

    def contact(parent, obj, key):
        # MuJoCo uses the convex hull of each section. Keep the recess open.
        if obj.is_empty():
            return
        from scipy.spatial import ConvexHull

        v = obj.to_mesh().vert_properties[:, :3].astype(float) * 0.001
        v = v[ConvexHull(v).vertices]
        ET.SubElement(asset, "mesh", name=key, vertex=vec(np.round(v, 8).ravel()))
        ET.SubElement(
            parent, "geom", name=key, type="mesh", mesh=key, rgba="0 0 0 0", group="3"
        )

    def clip(o, x, X, y, Y, z, Z):
        return o ^ m.Manifold.cube((X - x, Y - y, Z - z)).translate((x, y, z))

    cap = solid(triangles("paddle"))
    for i, x in enumerate(range(-48, 48, 12)):
        contact(paddle, clip(cap, x, x + 12, -20, 20, -10, 10), "pad" + str(i))
    shell = solid(triangles("housing")) + solid(triangles("lid"))
    contact(body, clip(shell, -72, 72, -48, 48, -1, 28), "bottom")
    for i, (x, X, y, Y) in enumerate(
        [
            (-72, 72, -48, 0),
            (-72, 72, 0, 8.15),
            (-72, 72, 39.85, 48),
            (-72, -48, 8.15, 39.85),
            (48, 72, 8.15, 39.85),
        ]
    ):
        contact(body, clip(shell, x, X, y, Y, 28, 47), "wall" + str(i))
    ET.indent(root)
    ET.ElementTree(root).write(D / "clock.xml")


def test():
    out = []
    for side in [-1, 1]:
        root = ET.parse(D / "clock.xml").getroot()
        root.find("compiler").set("meshdir", str(D.resolve()))
        tip = ET.SubElement(root.find("worldbody"), "body", mocap="true")
        ET.SubElement(tip, "geom", type="sphere", size=".004")
        model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mj.MjData(model)
        data.qpos[0] = -side * 0.0751
        touched = False
        for z in np.r_[
            np.full(500, 0.070),
            np.linspace(0.070, 0.0488, 750),
            np.linspace(0.0488, 0.070, 750),
            np.full(1500, 0.070),
        ]:
            data.mocap_pos[0] = [side * 0.028, 0.024, z]
            mj.mj_step(model, data)
            touched |= data.ncon > 0
        assert touched and side * data.qpos[0] > 0.074 and not data.ncon
        out.append(
            dict(
                pressed="right" if side > 0 else "left",
                after_release_rad=float(data.qpos[0]),
            )
        )
    (D / "press.json").write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == "__main__":
    import sys

    if "--build" in sys.argv:
        build()
    test()
