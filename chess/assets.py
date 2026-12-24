"""Sorbonne set. All public distances in m. Transform columns are local axes."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET
import json

DIR = Path(__file__).resolve().with_name("assets")


def mm(*v):
    return dict(zip("pnbrqk", np.array(v) / 1000))


HEIGHT = mm(42.9, 55, 63, 48, 75, 84)
BASE = mm(26.7, 30, 31, 30, 35, 35)
GRASP = mm(35.47, 46, 47, 42, 60, 66)
WIDTH = mm(14.86, 10, 19.6, 23, 21.8, 22.4)
PITCH = np.array([0.04423, 0.04454])
THICKNESS = 0.030
CLOCK_SIZE = np.array([0.135, 0.093, 0.040])
CLOCK_ANGLE = 0.070
CLOCK_PIVOT = np.array([0, 0.024, 0.0355])
CLOCK_PRESS = np.array([0.036, 0.024, 0.0465])


def s(a):
    return " ".join(f"{x:.10g}" for x in a)


def pose(T):
    T = np.asarray(T)
    return dict(
        pos=s(T[:3, 3]), quat=s(np.roll(Rotation.from_matrix(T[:3, :3]).as_quat(), 1))
    )


def node(root, k):
    obj = root.find(k)
    return obj if obj is not None else ET.SubElement(root, k)


def mesh(root, file):
    key = "ch_" + file
    a = node(root, "asset")
    if a.find(f"mesh[@name='{key}']") is None:
        ET.SubElement(a, "mesh", name=key, file=str(DIR / (file + ".stl")))
    return key


def vis(b, **kw):
    return ET.SubElement(
        b, "geom", contype="0", conaffinity="0", group="2", mass="0", **kw
    )


def solid(b, **kw):
    return ET.SubElement(
        b,
        "geom",
        group="3",
        rgba="0 0 0 0",
        friction=".5 .0004 .0001",
        condim="4",
        solref=".004 1",
        solimp=".95 .99 .0002",
        **kw,
    )


def add_piece(root, name, symbol, T):
    k = symbol.lower()
    b = ET.SubElement(node(root, "worldbody"), "body", name=name, **pose(T))
    ET.SubElement(b, "freejoint", name=name + "_free")
    spec = json.loads((DIR / "shapes.json").read_text())[k]
    ET.SubElement(b, "inertial", **spec["inertia"])
    a = node(root, "asset")
    color = "ivory" if symbol.isupper() else "ebony"
    if a.find(f"material[@name='ch_{color}']") is None:
        ET.SubElement(
            a,
            "material",
            name="ch_" + color,
            rgba=".95 .85 .57 1" if symbol.isupper() else ".104 .092 .09 1",
            specular=".38",
            shininess=".44",
        )
    vis(
        b,
        type="mesh",
        mesh=mesh(root, k),
        material="ch_" + color,
        name=name + "_visual",
    )
    for i, shape in enumerate(spec["collision"]):
        if "mesh" in shape:
            shape["mesh"] = mesh(root, shape["mesh"])
        solid(b, name=f"{name}_c{i}", **shape)
    return b


def texture(root, key):
    a = node(root, "asset")
    ET.SubElement(a, "texture", name=key, type="2d", file=str(DIR / (key + ".png")))
    ET.SubElement(
        a,
        "material",
        name=key,
        texture=key,
        texrepeat="1 1",
        specular=".10",
        shininess=".17",
    )
    return key


def add_board(root, T, thickness=THICKNESS):
    b = ET.SubElement(node(root, "worldbody"), "body", name="board", **pose(T))
    kw = dict(
        type="box",
        size=s([0.21625, 0.210, thickness / 2]),
        pos=s([0, 0, -thickness / 2]),
    )
    solid(b, name="board_top", **kw)
    vis(
        b,
        rgba=".51 .315 .17 1",
        type="box",
        size=kw["size"],
        pos=s([0, 0, -thickness / 2 - 0.00005]),
    )
    vis(
        b,
        name="board_face",
        material=texture(root, "ch_board"),
        type="box",
        size=".21625 .210 .00002",
        pos="0 0 -.00002",
    )
    return b


def add_clock(root, T):
    b = ET.SubElement(node(root, "worldbody"), "body", name="clock", **pose(T))
    vis(b, type="mesh", mesh=mesh(root, "case"), rgba=".25 .10 .105 1")
    solid(b, type="mesh", mesh=mesh(root, "case_lower"), name="clock_case")
    for sign in (-1, 1):
        solid(b, type="box", size=".008 .019 .004", pos=s([sign * 0.056, 0.021, 0.036]))
    solid(b, type="box", size=".052 .006 .004", pos="0 .001 .036")
    vis(
        b,
        type="box",
        size=".059 .020 .00025",
        pos="0 -.023 .02796",
        quat=".958923 .283667 0 0",
        material=texture(root, "ch_display"),
    )
    for x in [-0.040, 0, 0.040]:
        vis(
            b,
            type="box",
            size=".0065 .003 .001",
            pos=s([x, -0.035, 0.0214]),
            quat=".958923 .283667 0 0",
            rgba=".96 .96 .96 1",
        )
    r = ET.SubElement(b, "body", name="rocker", pos=s(CLOCK_PIVOT))
    # A slightly top-heavy rocker gives two stable stops without scripted state changes.
    ET.SubElement(
        r, "inertial", mass=".035", pos="0 0 .006", diaginertia="4e-6 4.3e-5 4.5e-5"
    )
    # axis-angle units follow compiler. Runtime angles always radians.
    c = root.find("compiler")
    angle = (
        CLOCK_ANGLE
        if c is not None and c.get("angle") == "radian"
        else np.degrees(CLOCK_ANGLE)
    )
    ET.SubElement(
        r,
        "joint",
        type="hinge",
        name="clock_tilt",
        axis="0 1 0",
        limited="true",
        range=s([-angle, angle]),
        damping=".00055",
        solreflimit=".004 1",
    )
    vis(r, type="mesh", mesh=mesh(root, "rocker"), rgba=".965 .966 .94 1")
    solid(r, type="mesh", mesh=mesh(root, "rocker"), name="clock_button")
    return b
