"""Blender 4.5 Cycles batch renderer. Input is one photo.state JSON object per line."""

import bpy, sys, json, math, argparse, os, time
from pathlib import Path
from mathutils import Matrix, Vector
import numpy as np

P = Path(__file__).resolve().parent
A = P / "assets"
arg = argparse.ArgumentParser()
arg.add_argument("jobs", type=Path)
arg.add_argument("--samples", type=int, default=5)
arg.add_argument("--metal", action="store_true")
arg.add_argument("--gpu", action="store_true")
arg.add_argument("--start", type=int, default=0)
arg.add_argument("--stop", type=int)
arg.add_argument("--stride", type=int, default=1)
arg.add_argument("--skip", action="store_true")
args = arg.parse_args(sys.argv[sys.argv.index("--") + 1 :])
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = args.samples
s.cycles.max_bounces = 2
s.cycles.diffuse_bounces = 1
s.cycles.glossy_bounces = 1
s.cycles.use_denoising = True
s.cycles.use_adaptive_sampling = False
s.render.use_persistent_data = True
s.render.resolution_percentage = 100
s.view_settings.view_transform = "Standard"
s.view_settings.exposure = -1.05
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
s.world = bpy.data.worlds.new("room")
s.world.color = (0.22, 0.25, 0.29)
bpy.ops.object.camera_add()
cam = s.camera = bpy.context.object
cam.data.sensor_fit = "HORIZONTAL"
cam.data.sensor_width = 36
cam.data.clip_start = 0.01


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
dark = mat("ebony", (0.008, 0.007, 0.006))
shell = mat("burgundy", (0.038, 0.013, 0.012), 0.27)
key = mat("rocker", (0.46, 0.51, 0.47), 0.34)
wood = mat("rim", (0.4, 0.22, 0.11), 0.47)
boardmat = mat("board", (1, 1, 1), 0.31, 0.24, P / "photo_wood.jpg")
display = mat("screen", (1, 1, 1), 0.29, 0.21, A / "ch_display.png")


def mesh(file, material, smooth=False):
    bpy.ops.wm.stl_import(filepath=str(A / (file + ".stl")))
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
templates = {}
for k in "pnbrqk":
    for c in [k, k.upper()]:
        o = mesh(k, dark if c == k else cream, True)
        o.hide_render = True
        templates[c] = o
pool = {k: [] for k in templates}
L = json.loads((P / "layout.json").read_text())
T = np.array(L["board"])
T[:3, 3] = L["table"]
W = np.linalg.inv(L["camera"]["T"]) @ T
K = np.array(L["camera"]["K"])


def uv(v):
    x, y, z = K @ (W @ np.r_[v[:], 1])[:3]
    return x / z / 1280, 1 - y / z / 720


back = P / "photo_table.jpg"
table = mat("table", (0.11, 0.155, 0.19), 0.8, 0.06, back if back.exists() else None)
plane((2.3, 1.4), table, uv).matrix_world = Matrix(T)


def light(name, width, height):
    bpy.ops.object.light_add(type="AREA")
    o = bpy.context.object
    o.name = name
    o.data.shape = "RECTANGLE"
    o.data.size = width
    o.data.size_y = height
    return o


main = light("ceiling panel", 0.44, 0.32)
fill = light("side window", 1.25, 0.84)
strip = light("overhead strip", 1.25, 0.045)


def aim(o, p, power, color):
    o.location = p
    o.rotation_euler = (
        (Vector((-0.07, -0.78, -0.1)) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
    )
    o.data.energy = power
    o.data.color = color


hand = {}
rest = json.loads((P / "photo_hand.json").read_text())
metal = mat("black anodized", (0.016, 0.017, 0.016), 0.48, 0.23)
with np.load(P / "photo_hand.npz") as data:
    for name in rest:
        meshdata = bpy.data.meshes.new(name)
        meshdata.from_pydata(data[name + "v"].tolist(), [], data[name + "f"].tolist())
        meshdata.materials.append(metal)
        o = bpy.data.objects.new(name, meshdata)
        s.collection.objects.link(o)
        hand[name] = o


def render(j):
    seed = j.get("seed")
    rng = np.random.default_rng(seed or 0)

    def u(a, b):
        return float(rng.uniform(a, b)) if seed is not None else (a + b) / 2

    w, h = j["size"]
    K = np.array(j["K"])
    fx, fy = K[0, 0], K[1, 1]
    cam.matrix_world = Matrix(j["T_world_cam"]) @ Matrix.Diagonal((1, -1, -1, 1))
    s.render.resolution_x = w
    s.render.resolution_y = h
    s.render.pixel_aspect_x = 1
    s.render.pixel_aspect_y = fx / fy
    cam.data.lens = 36 * fx / w
    cam.data.shift_x = ((w - 1) / 2 - K[0, 2]) / w
    cam.data.shift_y = (K[1, 2] - (h - 1) / 2) * fx / fy / w
    for name, o in hand.items():
        o.matrix_world = Matrix(
            j.get("hand", {}).get(name, Matrix(j["T_world_cam"]) @ Matrix(rest[name]))
        )
    B = Matrix(j["T_world_board"])
    C = Matrix(j["T_world_clock"])
    for o, t in board:
        o.matrix_world = B @ t
    for o, t in clock:
        o.matrix_world = C @ t
    rocker.matrix_world = C @ tr(0, 0.024, 0.0355) @ rot(j["tilt"], "Y")
    used = {k: 0 for k in pool}
    for item in j["pieces"]:
        k = item["symbol"]
        i = used[k]
        used[k] += 1
        if i == len(pool[k]):
            o = templates[k].copy()
            s.collection.objects.link(o)
            pool[k].append(o)
        o = pool[k][i]
        o.hide_render = False
        o.matrix_world = Matrix(item["T"])
    for k in pool:
        for o in pool[k][used[k] :]:
            o.hide_render = True
    warm = u(0.88, 1.06)
    gain = u(0.84, 1.13)
    aim(
        main,
        (u(-0.46, 0.01), u(-1.05, -0.75), 1.36),
        u(22, 40) * gain,
        (1, 0.98, min(warm, 1)),
    )
    aim(fill, (u(0.37, 0.95), -0.57, 0.92), u(8, 21) * gain, (0.87, 0.94, 1))
    aim(strip, (0, -1.12, 1.12), u(2, 7) * gain, (0.98, 1, 1))
    s.world.color = tuple(np.array([0.22, 0.25, 0.29]) * u(0.72, 1.3))
    for m, c, scale in [
        (cream, [0.91, 0.73, 0.4], u(0.8, 1.12)),
        (dark, [0.008, 0.007, 0.006], u(0.45, 1.7)),
    ]:
        bs(m)["Base Color"].default_value = (*np.minimum(1, np.array(c) * scale), 1)
        bs(m)["Roughness"].default_value = u(0.31, 0.52)
        bs(m)["Specular IOR Level"].default_value = u(0.09, 0.24)
    bs(boardmat)["Roughness"].default_value = u(0.14, 0.28)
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
    if args.skip and Path(j["output"]).exists():
        continue
    render(j)
    print("PHOTO", i, round(time.monotonic() - start, 2), j["output"], flush=True)
