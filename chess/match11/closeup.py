"""Synchronise the MuJoCo replay with the actual Cycles observation before each move."""

from common import *
import envelopes as env, arm_visual, subprocess
from replay import font
from PIL import Image, ImageDraw


def visual():
    root = ET.fromstring(
        '<mujoco><compiler angle="radian"/><visual><global offwidth="920" offheight="760"/><quality shadowsize="1536" offsamples="2"/><map znear=".001"/><headlight diffuse=".5 .5 .5" ambient=".46 .46 .46" specular=".12 .12 .12"/></visual></mujoco>'
    )
    arm.add_arm(root)
    arm_visual.add_visuals(root)
    a.add_board(root, B)
    w = root.find("worldbody")
    asset = root.find("asset")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="flat",
        rgb1=".30 .38 .44",
        width="128",
        height="128",
    )
    for g in arm.MODEL["world"]:
        root.find(".//geom[@name='%s']" % g["name"]).set(
            "rgba", ".17 .24 .29 1" if g["name"] == "working_surface" else "0 0 0 0"
        )
    for g in arm.MODEL["attachments"]:
        if g["body"] not in [b["name"] for b in arm.FINGERS]:
            root.find(".//geom[@name='%s']" % g["name"]).set("rgba", "0 0 0 0")
    clock = ET.parse(env.V2 / "leap/clock.xml")
    for mesh in clock.findall("asset/mesh"):
        if mesh.get("file"):
            mesh.set("file", str(env.V2 / "leap" / mesh.get("file")))
        asset.append(mesh)
    cb = clock.find("worldbody/body")
    cb.attrib.update(a.pose(C))
    w.append(cb)
    for k in "pnbrqk":
        ET.SubElement(
            asset,
            "mesh",
            name=k,
            file=str(env.V2 / "metric" / f"{k}.stl"),
            inertia="shell",
        )
    for sq, o in initial().items():
        b = ET.SubElement(w, "body", name=sq)
        ET.SubElement(b, "freejoint", name=sq + "_free")
        color = ".98 .88 .65 1" if o["symbol"].isupper() else ".20 .19 .19 1"
        ET.SubElement(b, "geom", type="mesh", mesh=o["symbol"].lower(), rgba=color)
    ET.SubElement(
        w,
        "light",
        pos=".35 -.5 1.2",
        dir="-.25 -.18 -1",
        diffuse=".62 .62 .62",
        specular=".28 .28 .28",
    )
    eye = np.array([-0.12, -0.22, 0.71])
    z = eye - [-0.055, 0.078, 0.052]
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    ET.SubElement(
        w,
        "camera",
        name="wide",
        pos=a.s(world(B, eye)),
        xyaxes=a.s(np.r_[B[:3, :3] @ x, B[:3, :3] @ np.cross(z, x)]),
        fovy="26",
    )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    for i in range(m.ngeom):
        if m.body(m.geom_bodyid[i]).name in (
            "base_link",
            "shoulder_link",
            "upper_arm_link",
            "forearm_link",
            "wrist_1_link",
            "wrist_2_link",
            "wrist_3_link",
            "tool0",
            "robotiq_arg2f_base_link",
        ):
            m.geom_rgba[i, 3] = 0
    return m


name = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "preview" else "latch11"


def rows():
    p = D / (name + ".partial")
    return list(
        map(
            json.loads,
            (p if p.exists() else D / (name + ".jsonl")).read_text().splitlines(),
        )
    )


def frames(r, renderer, d):
    i = r["i"]
    tag = f"{name}{i:02}"
    trace = np.load(W / (tag + ".npy"))
    im = Image.new("RGB", (1600, 900), "#101924")
    g = ImageDraw.Draw(im)

    def text(x, y, s, n=23, c="#eaf2fa", bold=False):
        g.text((x, y), s, font=font(n, bold), fill=c)

    text(32, 22, "Синдаров  —  Гукеш     /     Женева, партия 11", 34, bold=True)
    text(1260, 24, f"Полуход {i+1} из 136", 27, "#65deca", True)
    text(32, 85, "Захват в MuJoCo, запястье скрыто, скорость ×2", 23)
    text(962, 85, "Кадр с кисти перед ходом  ·  Cycles", 23)
    im.paste(
        Image.open(W / (tag + "-wrist.jpg"))
        .crop((310, 60, 1060, 590))
        .resize((606, 428)),
        (962, 125),
    )
    text(
        962,
        578,
        str(i // 2 + 1) + ("…" if i % 2 else ".") + r["san"],
        49,
        "#65deca",
        True,
    )
    text(962, 656, f"Движение и часы     {r['sim_s']:.1f} с", 27)
    text(962, 707, f"Зрение и план          {r['vision_s']+r['plan_s']:.1f} с", 27)
    text(
        962,
        768,
        (
            "Позиция распознана точно"
            if not r["vision"]
            else f"Ошибок на клетках до хода     {len(r['vision'])}"
        ),
        23,
    )
    turns = [f"{v:+g}°" for v in r.get("rotations", []) if v]
    caption = (
        "На d7 голова коня развёрнута на 45°"
        if i == 9
        else "Поперечный хват. Ошибка на c5 — 0,52 мм"
    )
    text(962, 810, caption, 22, "#acbdce")
    for n in np.arange(0, len(trace), 2):
        d.qpos[:] = trace[n]
        mj.mj_forward(m, d)
        renderer.update_scene(d, camera="wide")
        im.paste(Image.fromarray(renderer.render()), (32, 125))
        g.rectangle((32, 863, 1568, 870), fill="#2b3c4d")
        g.rectangle((32, 863, 32 + 1536 * n / len(trace), 870), fill="#65deca")
        yield im


def follow():
    import time

    n = 0
    while True:
        data = rows()
        for row in data[n:]:
            yield row
            n += 1
        if "watch" not in sys.argv or not (D / (name + ".partial")).exists():
            break
        time.sleep(3)


if __name__ == "__main__":
    m = visual()
    d = mj.MjData(m)
    r = mj.Renderer(m, height=718, width=904)
    for row in [rows()[9], rows()[43]]:
        if not row.get("ok"):
            continue
        i = row["i"]
        dst = W / f"{name}-clear{i:02}.mp4"
        if "preview" in sys.argv:
            list(frames(row, r, d))[15].resize((960, 540)).save(W / "preview.jpg")
            break
        if dst.exists():
            continue
        p = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1600x900",
                "-r",
                "25",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                str(dst),
            ],
            stdin=subprocess.PIPE,
        )
        for im in frames(row, r, d):
            p.stdin.write(im.tobytes())
        p.stdin.close()
        assert p.wait() == 0
    r.close()
