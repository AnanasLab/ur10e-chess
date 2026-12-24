"""LightFit Blender 4.5 Cycles batch renderer. Input is one photo.state JSON object per line."""

import bpy, sys, json, argparse, os, time
from pathlib import Path
from mathutils import Matrix, Vector
import numpy as np

P = Path(__file__).resolve().parents[2]
arg = argparse.ArgumentParser()
arg.add_argument("jobs", type=Path)
arg.add_argument("--legacy-clock", action="store_true")
arg.add_argument("--mesh", choices=["assets", "regulation", "metric"], default="metric")
arg.add_argument("--samples", type=int, default=8)
arg.add_argument("--metal", action="store_true")
arg.add_argument("--gpu", action="store_true")
arg.add_argument("--start", type=int, default=0)
arg.add_argument("--stop", type=int)
arg.add_argument("--stride", type=int, default=1)
arg.add_argument("--skip", action="store_true")
args = arg.parse_args(sys.argv[sys.argv.index("--") + 1 :])

if args.legacy_clock: raise ValueError("Use historical render.py for legacy clock")
bpy.context.window.scene=bpy.data.scenes['wrist']
s=bpy.context.scene
cam=s.camera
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
from robot_rig import owner, mesh_deltas
R = Vector(np.array(layout["board"])[:3, 2]).rotation_difference(Vector(n)).to_matrix()
align = R.to_4x4()
align.translation = Vector(center) - R @ Vector(layout["table"])
robot = {
    o: o.matrix_world.copy()
    for o in bpy.data.collections["Robot"].objects
    if not o.parent
}


def mat(name, rgb, rough=0.42, spec=0.35):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n = m.node_tree.nodes
    bs = n.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*rgb, 1)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Specular IOR Level"].default_value = spec
    return m


def mesh(file, material, smooth=False):
    path = Path(__file__).parent / args.mesh / (file + ".stl")
    bpy.ops.wm.stl_import(filepath=str(path))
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



tr=lambda *v: Matrix.Translation(v)
import leap
group=bpy.data.collections["Chess | recorded position"]
for o in group.objects:
    if o.name.startswith(("Piece ","Clock","rocker")): o.hide_render=True
    if o.name.endswith("finger_pad"): robot[o]=o.matrix_world.copy()
mesh_bodies = {o: owner(o.name) for o in robot}
top=bpy.data.objects["Chessboard.001"]
slab=bpy.data.objects["Chessboard"]
board=[(slab,top.matrix_world.inverted()@slab.matrix_world),(top,Matrix.Identity(4))]
assert top.active_material.name=="board" and bpy.data.images["Veneer.png"].packed_file
print("LightFit",top.matrix_world,[o.name for o in s.objects if o.type=="LIGHT"],flush=True)
def share(o):
    for col in list(o.users_collection): col.objects.unlink(o)
    group.objects.link(o)
clock,rocker=leap.build()
for o,_ in clock:share(o)
share(rocker)
cream,dark=[bpy.data.materials[k] for k in ("ivory","ebony")]
templates = {}
for k in "pnbrqk":
    for c in [k, k.upper()]:
        o = mesh(k, dark if c == k else cream, True)
        o.hide_render = True
        templates[c] = o
pool = {k: [] for k in templates}

writers={}
def setup(s):
    s.cycles.samples=args.samples
    s.cycles.use_denoising=True
    s.cycles.use_adaptive_sampling=False
    s.render.use_persistent_data=True
    s.render.resolution_percentage=100
    s.render.use_compositing=True
    s.render.use_sequencer=False
    s.render.image_settings.color_mode="RGB"
    s.render.image_settings.color_depth="8"
    s.render.image_settings.quality=97
    s.frame_set(1)
    s.cycles.device="CPU"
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

    tree=s.node_tree
    layer=bpy.context.view_layer
    layer.use_pass_object_index=True
    layer.pass_alpha_threshold=.5
    src=next(n for n in tree.nodes if n.type=="R_LAYERS")
    output=tree.nodes.new('CompositorNodeOutputFile')
    output.format.file_format='OPEN_EXR'
    output.format.color_mode='BW'
    output.format.color_depth='16'
    tree.links.new(src.outputs['IndexOB'],output.inputs[0])
    return output


def labels(j,path):
    writer=writers[s.name]
    writer.base_path=str(path.parent)
    writer.file_slots[0].path=path.stem+'-id-'
    for o in s.objects:
        o.pass_index=0
    if hasattr(labels,'clutter'):
        labels.clutter.hide_render=True
    if 'obstacle' in j:
        i=j['scene']
        material=mat('table object',[(.12,.24,.34),(.46,.35,.21),(.03,.04,.04),(.42,.1,.05)][i%4])
        height=.016+.013*(i%5)
        if i%2:
            bpy.ops.mesh.primitive_cylinder_add(vertices=64,radius=.027,depth=height)
            obj=bpy.context.object
            obj.data.materials.append(material)
        else:
            obj=cube((.070,.044,height),material,.003)
        share(obj)
        obj.matrix_world=align@Matrix(j['obstacle'])@tr(0,0,height/2)
        obj.pass_index=6
        labels.clutter=obj
        bpy.context.view_layer.update()
        data=obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        data.calc_loop_triangles()
        triangles=np.array([[tuple(data.vertices[k].co) for k in f.vertices] for f in data.loop_triangles])
        triangles[:,:,2]+=height/2
        np.save(path.with_suffix('.mesh.npy'),triangles)
    for o in robot:
        o.pass_index=5
    board[1][0].pass_index=1
    board[0][0].pass_index=2
    for obj,_ in clock:
        obj.pass_index=3
    rocker.pass_index=4
    count={k:0 for k in pool}
    for i,item in enumerate(j['pieces'],10):
        k=item['symbol']
        pool[k][count[k]].pass_index=i
        count[k]+=1
    cam.data.sensor_width=36
    cam.data.clip_start=.09 if s.name in ('left','right') else .01
    cam.data.dof.focus_distance=j.get('focus',float(np.linalg.norm(np.array(j['T_world_cam'])[:3,3]-np.array(j['T_world_board'])[:3,3])))
    cam.data.dof.aperture_fstop=22
def save_ids(path):
    image=bpy.data.images.load(str(path.with_name(path.stem+'-id-0001.exr')))
    w,h=image.size
    pixels=np.empty(w*h*4,np.float32)
    image.pixels.foreach_get(pixels)
    ids=pixels.reshape(h,w,4)[::-1,:,0]
    assert np.array_equal(ids,ids.astype(np.uint8))
    tmp=path.with_suffix(".part.npy")
    np.save(tmp,ids.astype(np.uint8))
    os.replace(tmp,path.with_suffix(".npy"))
    bpy.data.images.remove(image)
    path.with_name(path.stem+"-id-0001.exr").unlink()

def render(j):
    global s,cam
    view=j.get("view", "shoulder_down" if "-shoulder." in j["output"] else "wrist")
    name={"side":"shoulder_down","shoulder":"shoulder_down"}.get(view,view)
    if name not in ("left","right","shoulder_down"):name="wrist"
    s=bpy.data.scenes[name]
    bpy.context.window.scene=s
    if name not in writers:writers[name]=setup(s)
    cam=s.camera
    cam.data.sensor_fit="HORIZONTAL"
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
    deltas = mesh_deltas(j)
    for o, initial in robot.items():
        o.matrix_world = align @ Matrix(deltas[mesh_bodies[o]]) @ align.inverted() @ initial
    B = align @ Matrix(j["T_world_board"])
    C = align @ Matrix(j["T_world_clock"])
    for o, t in board:
        o.matrix_world = B @ t
    for o, t in clock:
        o.matrix_world = C @ t
    rocker.matrix_world = C @ leap.paddle_pose(j["tilt"])
    used = {k: 0 for k in pool}
    for item in j["pieces"]:
        k = item["symbol"]
        i = used[k]
        used[k] += 1
        if i == len(pool[k]):
            o = templates[k].copy()
            group.objects.link(o)

            pool[k].append(o)
        o = pool[k][i]
        o.hide_render = False
        o.matrix_world = align @ Matrix(item["T"])

    for k in pool:
        for o in pool[k][used[k]:]: o.hide_render=True
    path = Path(j["output"]).resolve()
    path.parent.mkdir(exist_ok=True, parents=True)
    s.render.image_settings.file_format = "PNG" if path.suffix == ".png" else "JPEG"
    tmp = path.with_name("." + path.name)
    s.render.filepath = str(tmp)
    labels(j,path)
    bpy.ops.render.render(write_still=True)
    os.replace(tmp,path)
    save_ids(path)


ack_fd = os.environ.get("CHESS_RENDER_ACK_FD")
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
    if args.skip and Path(j["output"]).exists() and Path(j["output"]).with_suffix(".npy").exists():
        continue
    render(j)
    if ack_fd is not None:
        os.write(int(ack_fd), (json.dumps(j["output"]) + "\n").encode())
    print("PHOTO", i, round(time.monotonic() - start, 2), j["output"], flush=True)
