"""Blender finishing pass, run once after sculpt.py. Units in mm while smoothing."""

import bpy, os
from pathlib import Path

for f in sorted(
    (Path(__file__).parent / os.getenv("CHESS_MESH", "assets")).glob("*.stl")
):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.stl_import(filepath=str(f), global_scale=1000)
    o = bpy.context.object
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    assert o.dimensions.z > 40, tuple(o.dimensions)
    o.data.remesh_voxel_size = 0.19 if f.stem == "n" else 0.24
    bpy.ops.object.voxel_remesh()
    for name, kind in [("round", "SMOOTH"), ("reduce", "DECIMATE")]:
        mod = o.modifiers.new(name, kind)
        if kind == "SMOOTH":
            mod.factor = 0.94
            mod.iterations = 32 if f.stem == "n" else 16
        else:
            mod.ratio = min(1.0, 42000 / (2 * len(o.data.polygons)))
        bpy.ops.object.modifier_apply(modifier=name)
    h = dict(p=42.9, n=55, b=63, r=48, q=75, k=84)[f.stem]
    low = min(v.co.z for v in o.data.vertices)
    high = max(v.co.z for v in o.data.vertices)
    for v in o.data.vertices:
        v.co.z = max(0, (v.co.z - low - 0.04) * h / (high - low - 0.04))
    bpy.ops.wm.stl_export(
        filepath=str(f), global_scale=0.001, export_selected_objects=True
    )
