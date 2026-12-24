"""LEAP visual assembly. All transforms returned relative to the table origin."""

import bpy, math
from pathlib import Path
from mathutils import Matrix

D = Path(__file__).parent / "leap"
tr = lambda x, y, z: Matrix.Translation((x * 0.001, y * 0.001, z * 0.001))
front = tr(0, -21, 28.08) @ Matrix.Rotation(math.atan(0.52), 4, "X")


def paddle_pose(tilt):
    return tr(0, 24, 39.91) @ Matrix.Rotation(tilt, 4, "Y")


def material(name, color, rough, spec=0.35):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes.get("Principled BSDF").inputs
    p["Base Color"].default_value = (*color, 1)
    p["Roughness"].default_value = rough
    p["Specular IOR Level"].default_value = spec
    return m


def part(name, m):
    bpy.ops.wm.stl_import(filepath=str(D / (name + ".stl")))
    o = bpy.context.object
    o.data.materials.append(m)
    bpy.ops.object.shade_smooth_by_angle(angle=0.64)
    return o


def screen(side):
    m = material(side, (0.3, 0.3, 0.2), 0.26, 0.24)
    n = m.node_tree.nodes
    link = m.node_tree.links.new
    tex = n.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(D / (side + ".png")))
    uv = n.new("ShaderNodeTexCoord")
    link(uv.outputs["Generated"], tex.inputs["Vector"])
    # LCD contrast falls off when looking across the display.
    geo = n.new("ShaderNodeNewGeometry")
    dot = n.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    link(geo.outputs["Normal"], dot.inputs[0])
    link(geo.outputs["Incoming"], dot.inputs[1])
    ramp = n.new("ShaderNodeMapRange")
    ramp.inputs["From Min"].default_value = 0.88
    ramp.inputs["From Max"].default_value = 0.98
    link(dot.outputs["Value"], ramp.inputs["Value"])
    mix = n.new("ShaderNodeMixRGB")
    mix.inputs[1].default_value = (0.17, 0.145, 0.116, 1)
    link(ramp.outputs[0], mix.inputs[0])
    link(tex.outputs[0], mix.inputs[2])
    link(mix.outputs[0], n.get("Principled BSDF").inputs["Base Color"])
    return part("glass", m)


def label(text, w, h):
    bpy.ops.object.text_add()
    o = bpy.context.object
    o.data.body = text
    o.data.align_x = "CENTER"
    o.data.align_y = "CENTER"
    o.data.shear = 0.12 if text.startswith("LEAP") else 0
    o.data.offset = 0.014
    bpy.ops.object.convert(target="MESH")
    xs = [v.co.x for v in o.data.vertices]
    ys = [v.co.y for v in o.data.vertices]
    for v in o.data.vertices:
        v.co.x = (v.co.x - (min(xs) + max(xs)) / 2) * w * 0.001 / (max(xs) - min(xs))
        v.co.y = (v.co.y - (min(ys) + max(ys)) / 2) * h * 0.001 / (max(ys) - min(ys))
    return o


def build():
    shell = material("Burgundy ABS", (0.035, 0.008, 0.010), 0.32, 0.36)
    key = material("Ivory ABS", (0.57, 0.53, 0.47), 0.31)
    ink = material("Printed legends", (0.85, 0.82, 0.77), 0.43)
    fixed = [(part(k, shell), Matrix.Identity(4)) for k in ["housing", "lid"]]
    for x, k in [(-27, "left"), (27, "right")]:
        fixed.append((screen(k), front @ tr(x, 0, -0.96)))
    for x in [-32, 0, 32]:
        fixed.append((part("key", key), front @ tr(x, -17.5, 0.31)))
    for text, x, y, w, h in [
        ("LEAP", -0.7, 15.2, 21, 5),
        ("R", 11.4, 17.1, 1.1, 1.4),
        ("+", -32, -11.3, 2.7, 2.6),
        ("> II / O", 0, -11.3, 8.2, 2),
        ("-", 32, -11.3, 2.7, 0.45),
    ]:
        o = label(text, w, h)
        o.data.materials.append(ink)
        fixed.append((o, front @ tr(x, y, 0.10)))
    paddle = part("paddle", key)
    return fixed, paddle
