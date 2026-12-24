"""Render both mesh generations with identical cameras, materials and lights."""

import bpy, math, sys, os
from mathutils import Vector
from pathlib import Path

D = Path(__file__).resolve().parent
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = 18
s.view_settings.look = "AgX - Medium High Contrast"
s.cycles.use_denoising = True
s.render.resolution_x = s.render.resolution_y = 320
s.render.resolution_percentage = 100
s.world = bpy.data.worlds.new("studio")
s.world.color = (0.14, 0.14, 0.14)


def aim(o, p):
    o.rotation_euler = (Vector(p) - o.location).to_track_quat("-Z", "Y").to_euler()


for xyz, power in [((2, -3, 5), 390), ((-3, 2, 4), 260)]:
    bpy.ops.object.light_add(type="AREA", location=xyz)
    o = bpy.context.object
    o.data.energy = power
    o.data.size = 2
    aim(o, (0, 0, 0))
bpy.ops.mesh.primitive_plane_add(size=200)
floor = bpy.data.materials.new("gray")
floor.diffuse_color = (0.21, 0.21, 0.23, 1)
bpy.context.object.data.materials.append(floor)
bpy.ops.object.camera_add()
s.camera = c = bpy.context.object
c.data.lens = 64
for k, e, yaw, h in zip(
    "pnbrqk",
    [26, 34, 32, 27, 47, 23],
    [0, -19, 0, 0, 0, 12],
    (
        [42.9, 55, 63, 48, 81, 96]
        if os.getenv("CHESS_MESH") == "metric"
        else [42.9, 55, 63, 48, 75, 84]
    ),
):
    for tag, d in [("old", D.parents[1]), ("new", D)]:
        bpy.ops.wm.stl_import(
            filepath=str(
                d
                / (os.getenv("CHESS_MESH", "assets") if tag == "new" else "assets")
                / (k + ".stl")
            ),
            global_scale=10,
        )
        o = bpy.context.object
        o.rotation_euler.z = math.radians(yaw)
        bpy.ops.object.shade_smooth_by_angle(angle=0.62)
        m = bpy.data.materials.new(k)
        m.use_nodes = True
        b = m.node_tree.nodes.get("Principled BSDF")
        b.inputs["Base Color"].default_value = (
            (0.009, 0.009, 0.01, 1) if k in "rk" else (0.9, 0.65, 0.19, 1)
        )
        b.inputs["Roughness"].default_value = 0.31
        o.data.materials.append(m)
        a = math.radians(e)
        p = Vector((0.025 if k == "n" else 0, 0, h * 0.005))
        c.location = p + Vector((0, -math.cos(a), math.sin(a))) * h * 0.0228
        aim(c, p)
        s.render.filepath = str(Path(sys.argv[-1]).resolve() / (tag + k + ".png"))
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(o, do_unlink=True)
