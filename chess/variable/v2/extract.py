"""Export evaluated solid meshes in the same table coordinates as render.py."""

import bpy, numpy as np, json, sys
from mathutils import Vector
from pathlib import Path

root = Path(__file__).resolve().parents[2]
L = json.loads((root / "layout.json").read_text())
surface = bpy.data.objects["working_surface"]
v = np.array([surface.matrix_world @ p.co for p in surface.data.vertices])
center = v.mean(0)
n = np.linalg.svd(v - center)[2][-1]
if n[2] < 0:
    n = -n
center += n * ((v - center) @ n).max()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from surface import seat_fasteners

seat_fasteners(center, n)
R = np.array(
    Vector(np.array(L["board"])[:3, 2]).rotation_difference(Vector(n)).to_matrix()
)
axes = R @ np.array(L["board"])[:3, :3]
deps = bpy.context.evaluated_depsgraph_get()
out = {}
for group in ("Stand", "Clear PMMA | both long sides", "C1 housing", "C2 housing"):
    for o in bpy.data.collections[group].all_objects:
        if o.type != "MESH" or o.hide_render:
            continue
        obj = o.evaluated_get(deps)
        v = np.array([obj.matrix_world @ p.co for p in obj.data.vertices])
        if not len(v):
            continue
        v = (v - center) @ axes
        if o != surface and (v[:, 2].max() < 0 or v[:, 2].min() > 0.30):
            continue
        if o.name == "Carpet":
            continue
        # Treat disconnected fasteners separately so their hull cannot fill the table.
        parent = list(range(len(v)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for e in obj.data.edges:
            a, b = e.vertices
            parent[find(a)] = find(b)
        groups = {}
        for i, q in enumerate(v):
            groups.setdefault(find(i), []).append(q)
        for i, part in enumerate(groups.values()):
            out[o.name + (":" + str(i) if len(groups) > 1 else "")] = np.unique(
                np.round(part, 6), axis=0
            ).tolist()
Path(sys.argv[-1]).write_text(json.dumps(out))
print(len(out), list(out)[-35:])
