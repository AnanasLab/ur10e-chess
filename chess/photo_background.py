"""Optional local rebuild from Sorbonne FivePlanes.blend in Blender 4.5."""

import bpy, json
from mathutils import Matrix
from pathlib import Path

P = Path(__file__).resolve().parent
s = bpy.data.scenes["Clean wrist"]
for n in ("Robot", "Calibration"):
    s.view_layers[0].layer_collection.children[n].exclude = True
for o in bpy.data.collections["Robot"].objects:
    o.hide_render = True
c = s.camera
c.parent = None
c.constraints.clear()
L = json.load((P / "layout.json").open())
c.matrix_world = Matrix(L["camera"]["T"]) @ Matrix.Diagonal((1, -1, -1, 1))
c.data.sensor_fit = "HORIZONTAL"
c.data.sensor_width = 36
c.data.lens = 36 * 651.44 / 1280
c.data.shift_x = 0
c.data.shift_y = 0
s.render.resolution_x = 1280
s.render.resolution_y = 720
s.render.resolution_percentage = 100
s.cycles.samples = 10
s.cycles.device = "CPU"
s.cycles.use_denoising = True
s.render.filepath = str(P / "photo_table.jpg")
s.render.image_settings.file_format = "JPEG"
s.render.image_settings.quality = 95
bpy.ops.render.render(scene=s.name, write_still=True)
