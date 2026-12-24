"""Blender 4.5 Cycles batch renderer. Input is one photo.state JSON object per line."""

import bpy, sys, json, math, argparse, os, time
from pathlib import Path
from mathutils import Matrix, Vector
import numpy as np

P = Path(__file__).resolve().parents[2]
A = P / "assets"
arg = argparse.ArgumentParser()
arg.add_argument("jobs", type=Path)
arg.add_argument("--legacy-clock", action="store_true")
arg.add_argument("--mesh", choices=["assets", "regulation", "metric"], default="metric")
arg.add_argument("--samples", type=int, default=5)
arg.add_argument("--metal", action="store_true")
arg.add_argument("--gpu", action="store_true")
arg.add_argument("--start", type=int, default=0)
arg.add_argument("--stop", type=int)
arg.add_argument("--stride", type=int, default=1)
arg.add_argument("--skip", action="store_true")
args = arg.parse_args(sys.argv[sys.argv.index("--") + 1 :])
bpy.context.window.scene = bpy.data.scenes["Clean wrist"]
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = args.samples
s.cycles.max_bounces = 12
s.cycles.diffuse_bounces = 1
s.cycles.glossy_bounces = 4
s.cycles.use_denoising = True
s.cycles.use_adaptive_sampling = False
s.render.use_persistent_data = True
s.render.resolution_percentage = 100
s.view_settings.view_transform = "Standard"
s.cycles.transmission_bounces = 10
s.render.image_settings.color_mode = "RGB"
s.render.image_settings.quality = 97
if args.gpu or args.metal:
    pref = bpy.context.preferences.addons["cycles"].preferences
    pref.compute_device_type = "METAL" if args.metal else "OPTIX"
    pref.get_devices()
    for dev in pref.devices:
        dev.use = dev.type == pref.compute_device_type
    assert any(d.use for d in pref.devices), list(pref.devices)
    s.cycles.device = "GPU"
    s.cycles.denoiser = "OPENIMAGEDENOISE" if args.metal else "OPTIX"
    s.cycles.denoising_use_gpu = True
cam = s.camera
cam.data.sensor_fit = "HORIZONTAL"
cam.data.clip_start = 0.01
# Express all generated poses, including camera extrinsics, in Rounded's table frame.
surface = bpy.data.objects["working_surface"]
verts = np.array([surface.matrix_world @ v.co for v in surface.data.vertices])
center = verts.mean(0)
n = np.linalg.svd(verts - center)[2][-1]
if n[2] < 0:
    n = -n
center += n * ((verts - center) @ n).max()
layout = json.loads((P / "layout.json").read_text())
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bounds import collision
from surface import seat_fasteners

seat_fasteners(center, n)
R = Vector(np.array(layout["board"])[:3, 2]).rotation_difference(Vector(n)).to_matrix()
align = R.to_4x4()
align.translation = Vector(center) - R @ Vector(layout["table"])
base_camera = cam.matrix_world.copy()
robot = {
    o: o.matrix_world.copy()
    for o in bpy.data.collections["Robot"].objects
    if not o.parent
}
hand = {}
rest = {}


def mat(name, rgb, rough=0.42, spec=0.35, tex=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n = m.node_tree.nodes
    bs = n.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*rgb, 1)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Specular IOR Level"].default_value = spec
    if tex:
        t = n.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(str(tex))
        t.extension = "EXTEND"
        m.node_tree.links.new(t.outputs[0], bs.inputs["Base Color"])
    return m


def bs(m):
    return m.node_tree.nodes["Principled BSDF"].inputs


cream = mat("ivory", (0.91, 0.73, 0.4))
dark = mat("ebony", (0.012, 0.008, 0.007))
shell = mat("burgundy", (0.038, 0.013, 0.012), 0.27)
key = mat("rocker", (0.46, 0.51, 0.47), 0.34)
wood = mat("rim", (0.4, 0.22, 0.11), 0.47)
boardmat = mat("board", (1, 1, 1), 0.31, 0.24, P / "photo_wood.jpg")
display = mat("screen", (1, 1, 1), 0.29, 0.21, A / "ch_display.png")


def mesh(file, material, smooth=False):
    bpy.ops.wm.stl_import(
        filepath=str(
            (Path(__file__).parent / args.mesh if file in list("pnbrqk") else A)
            / (file + ".stl")
        )
    )
    o = bpy.context.object
    o.data.materials.append(material)
    if smooth:
        import bmesh

        bm = bmesh.new()
        bm.from_mesh(o.data)
        for f in bm.faces:
            f.smooth = True
        for e in bm.edges:
            e.smooth = e.calc_face_angle(0) < 0.58
        bm.to_mesh(o.data)
        bm.free()
    return o


def cube(size, material, bevel=0):
    bpy.ops.mesh.primitive_cube_add(size=1)
    o = bpy.context.object
    for v in o.data.vertices:
        v.co = Vector([a * b for a, b in zip(v.co, size)])
    o.data.materials.append(material)
    if bevel:
        b = o.modifiers.new("edge", "BEVEL")
        b.width = bevel
        b.segments = 3
    return o


def plane(size, material, uv=None):
    bpy.ops.mesh.primitive_plane_add(size=1)
    o = bpy.context.object
    for v in o.data.vertices:
        v.co.x *= size[0]
        v.co.y *= size[1]
    if uv:
        for i, l in enumerate(o.data.loops):
            o.data.uv_layers.active.data[i].uv = uv(o.data.vertices[l.vertex_index].co)
    o.data.materials.append(material)
    return o


def tr(*v):
    return Matrix.Translation(v)


def rot(a, axis):
    return Matrix.Rotation(a, 4, axis)


board = [
    (cube((0.4325, 0.42, 0.03), wood, 0.001), tr(0, 0, -0.0151)),
    (plane((0.432, 0.4195), boardmat), Matrix.Identity(4)),
]
import leap

if args.legacy_clock:
    clock = [
        (mesh("case", shell, True), Matrix.Identity(4)),
        (plane((0.118, 0.040), display), tr(0, -0.0232, 0.0284) @ rot(0.575, "X")),
    ]
    for x in (-0.04, 0, 0.04):
        clock.append(
            (
                cube((0.013, 0.006, 0.003), key, 0.001),
                tr(x, -0.035, 0.0214) @ rot(0.575, "X"),
            )
        )
    rocker = mesh("rocker", key, True)
else:
    clock, rocker = leap.build()
templates = {}
for k in "pnbrqk":
    for c in [k, k.upper()]:
        o = mesh(k, dark if c == k else cream, True)
        o.hide_render = True
        templates[c] = o
pool = {k: [] for k in templates}
bpy.ops.object.light_add(type="AREA")
panel = bpy.context.object
panel.data.shape = "RECTANGLE"
panel.data.size_y = 0.52
receivers = bpy.data.collections.new("Chess light receivers")
panel.light_linking.receiver_collection = receivers
for o, _ in board + clock:
    receivers.objects.link(o)
receivers.objects.link(rocker)
panel.data.color = (1, 0.69, 0.50)
# The real wood is warmer than the grey acrylic under the same lighting.
nodes = boardmat.node_tree
tex = next(n for n in nodes.nodes if n.type == "TEX_IMAGE")
tint = nodes.nodes.new("ShaderNodeMixRGB")
tint.blend_type = "MULTIPLY"
tint.inputs[0].default_value = 1
tint.inputs[2].default_value = (1.34, 0.87, 0.94, 1)
nodes.links.new(tex.outputs[0], tint.inputs[1])
nodes.links.new(tint.outputs[0], bs(boardmat)["Base Color"])

from surface import rail_poses

rails = rail_poses(center, n)
metal = bpy.data.materials["Anodized aluminium"]


def render(j):
    seed = j.get("seed")
    rng = np.random.default_rng(seed or 0)

    def u(a, b):
        return float(rng.uniform(a, b)) if seed is not None else (a + b) / 2

    w, h = j["size"]
    K = np.array(j["K"])
    fx, fy = K[0, 0], K[1, 1]
    cam.matrix_world = (
        align @ Matrix(j["T_world_cam"]) @ Matrix.Diagonal((1, -1, -1, 1))
    )
    s.render.resolution_x = w
    s.render.resolution_y = h
    s.render.pixel_aspect_x = 1
    s.render.pixel_aspect_y = fx / fy
    cam.data.lens = 36 * fx / w
    cam.data.shift_x = ((w - 1) / 2 - K[0, 2]) / w
    cam.data.shift_y = (K[1, 2] - (h - 1) / 2) * fx / fy / w
    wrist = (
        align
        @ Matrix(j.get("T_world_wrist", j["T_world_cam"]))
        @ Matrix.Diagonal((1, -1, -1, 1))
    )
    for o, initial in robot.items():
        o.matrix_world = wrist @ base_camera.inverted() @ initial
    for name, o in hand.items():
        o.matrix_world = Matrix(
            j.get("hand", {}).get(name, Matrix(j["T_world_cam"]) @ Matrix(rest[name]))
        )
    B = align @ Matrix(j["T_world_board"])
    C = align @ Matrix(j["T_world_clock"])
    for o, t in board:
        o.matrix_world = B @ t
    for o, t in clock:
        o.matrix_world = C @ t
    rocker.matrix_world = C @ (
        tr(0, 0.024, 0.0355) @ rot(j["tilt"], "Y")
        if args.legacy_clock
        else leap.paddle_pose(j["tilt"])
    )
    used = {k: 0 for k in pool}
    for item in j["pieces"]:
        k = item["symbol"]
        i = used[k]
        used[k] += 1
        if i == len(pool[k]):
            o = templates[k].copy()
            s.collection.objects.link(o)
            receivers.objects.link(o)
            pool[k].append(o)
        o = pool[k][i]
        o.hide_render = False
        o.matrix_world = align @ Matrix(item["T"])
    for k in pool:
        for o in pool[k][used[k] :]:
            o.hide_render = True
    panel.location = (u(-0.43, -0.10), u(-1.15, -0.72), 1.44)
    panel.data.energy = u(12, 30)
    panel.data.size = u(0.38, 0.75)
    s.view_settings.exposure = u(-1.12, -0.72)
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = u(0.69, 0.85)
    cam.data.dof.aperture_fstop = u(10, 24)
    for m, c, scale in [
        (cream, [1.0, 0.65, 0.37], u(0.8, 1.12)),
        (dark, [0.012, 0.008, 0.007], u(0.45, 1.7)),
    ]:
        bs(m)["Base Color"].default_value = (*np.minimum(1, np.array(c) * scale), 1)
        bs(m)["Roughness"].default_value = u(0.23, 0.58)
        bs(m)["Specular IOR Level"].default_value = u(0.12, 0.40)
    bs(boardmat)["Roughness"].default_value = u(0.15, 0.34)
    for obj, orig, fixed in rails:
        obj.matrix_world = fixed
    bs(metal)["Base Color"].default_value = (0.29, 0.31, 0.33, 1)
    bs(metal)["Roughness"].default_value = 0.31
    s.view_settings.exposure += 0.18
    s.cycles.seed = int(seed or 0) % 2147483647
    path = Path(j["output"]).resolve()
    path.parent.mkdir(exist_ok=True, parents=True)
    s.render.image_settings.file_format = "PNG" if path.suffix == ".png" else "JPEG"
    tmp = path.with_name("." + path.name)
    s.render.filepath = str(tmp)
    bpy.ops.render.render(write_still=True)
    os.replace(tmp, path)


start = time.monotonic()
for i, line in enumerate(sys.stdin if str(args.jobs) == "-" else args.jobs.open()):
    if args.stop is not None and i >= args.stop:
        break
    if i < args.start or (i - args.start) % args.stride:
        continue
    j = json.loads(line)
    issue = collision(np.asarray(j["T_world_board"]), np.asarray(j["T_world_clock"]))
    if issue:
        raise ValueError(f"{i}: {issue}")
    if args.skip and Path(j["output"]).exists():
        continue
    render(j)
    print("PHOTO", i, round(time.monotonic() - start, 2), j["output"], flush=True)
