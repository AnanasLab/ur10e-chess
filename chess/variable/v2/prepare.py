import bpy, os

s = bpy.data.scenes["Clean wrist"]
bpy.context.window.scene = s
for other in list(bpy.data.scenes):
    if other != s:
        bpy.data.scenes.remove(other)
for im in list(bpy.data.images):
    if im.name not in ("Back.png", "Floor.png", "East.png"):
        bpy.data.images.remove(im)
for c in ["Calibration"]:
    bpy.data.collections.remove(bpy.data.collections[c])
print(
    "camera",
    s.camera.matrix_world,
    s.camera.constraints[:],
    s.use_nodes,
    s.cycles.max_bounces,
    s.cycles.transmission_bounces,
)
for o in s.objects:
    if any(
        k in o.name.lower()
        for k in [
            "surface",
            "tabletop",
            "splat",
            "baked",
            "ceiling panel",
            "finger_pad",
            "clear span",
        ]
    ):
        print(
            o.name,
            o.hide_render,
            tuple(round(x, 4) for x in o.location),
            tuple(round(x, 4) for x in o.dimensions),
            [m.name for m in o.material_slots],
        )
print([(c.name, c.hide_render) for c in bpy.data.collections])
bpy.data.orphans_purge(do_recursive=True)
bpy.ops.wm.save_as_mainfile(
    filepath=os.path.abspath("work/v2/clean.blend"), compress=True
)
