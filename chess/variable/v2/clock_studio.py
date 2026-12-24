import bpy, sys, math
from pathlib import Path
from mathutils import Vector

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from leap import *

bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
fixed, p = build()
for o, T in fixed:
    o.matrix_world = T
for frame, angle in [(1, 0.0751), (2, -0.0751)]:
    p.matrix_world = paddle_pose(angle)
    p.keyframe_insert(data_path="rotation_euler", frame=frame)
s.frame_start = 1
s.frame_end = 2
s.frame_set(1)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=str(D / "LEAP.blend"), compress=True)
s.render.engine = "CYCLES"
s.cycles.samples = 16
s.cycles.use_denoising = True
s.render.resolution_x = 800
s.render.resolution_y = 480
s.render.resolution_percentage = 100
s.world = bpy.data.worlds.new("room")
s.world.color = (0.32, 0.32, 0.32)


def aim(o):
    o.rotation_euler = (
        (Vector((0, 0, 0.022)) - o.location).to_track_quat("-Z", "Y").to_euler()
    )


bpy.ops.mesh.primitive_plane_add(size=3)
bpy.context.object.data.materials.append(material("table", (0.28, 0.155, 0.07), 0.45))
for xyz, power in [((0.25, -0.23, 0.38), 3.7), ((-0.35, 0.16, 0.3), 4.8)]:
    bpy.ops.object.light_add(type="AREA", location=xyz)
    o = bpy.context.object
    o.data.energy = power
    o.data.size = 0.22
    aim(o)
bpy.ops.object.camera_add()
s.camera = c = bpy.context.object
c.data.lens = 46
for name, frame, xyz in [
    ("front", 1, (0, -0.19, 0.189)),
    ("oblique", 2, (0.155, -0.175, 0.127)),
    ("back", 2, (-0.17, 0.18, 0.079)),
    ("top", 1, (0, -0.012, 0.29)),
]:
    s.frame_set(frame)
    c.location = xyz
    aim(c)
    s.render.filepath = str(Path(sys.argv[-1]).resolve() / (name + ".png"))
    bpy.ops.render.render(write_still=True)
