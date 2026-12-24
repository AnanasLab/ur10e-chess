"""Render recorded states only. This viewer never supplies frames to the policy."""

import argparse, subprocess
from PIL import Image, ImageDraw, ImageFont
from scene import *


def camera(m):
    i = m.camera("overview").id
    pos = world(B, [0.24, -0.63, 0.79])
    target = world(B, [-0.035, 0, 0.05])
    z = pos - target
    z /= np.linalg.norm(z)
    x = np.cross(N, z)
    x /= np.linalg.norm(x)
    # Screen right points towards file h, with white closest.
    m.cam_pos[i] = pos
    m.cam_quat[i] = np.roll(
        Rotation.from_matrix(np.stack([x, np.cross(z, x), z], 1)).as_quat(), 1
    )
    m.cam_fovy[i] = 40
    for g in arm.MODEL["world"]:
        if g["name"] != "working_surface":
            m.geom_rgba[m.geom(g["name"]).id, 3] = 0
    m.vis.quality.offsamples = 1
    m.vis.quality.shadowsize = 1024
    m.light_castshadow[:] = True
    m.vis.headlight.diffuse[:] = 0.32
    m.vis.headlight.ambient[:] = 0.39


def font(size, bold=False):
    for p in [
        f"/System/Library/Fonts/Supplemental/Arial{' Bold' if bold else ''}.ttf",
        f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main(path, out, speed, still):
    report = json.loads((path / "run.json").read_text())
    tr = np.load(path / "trace.npz")
    q = tr["q"]
    dt = float(tr["dt"])
    m, d, r, _ = build(report["seed"], report["fen"], visual=True)
    camera(m)
    # Forward kinematics on saved poses, with sleep disabled for random access.
    m.opt.enableflags = 0
    title = font(31, True)
    body = font(23)
    small = font(19)
    moves = report["moves"]
    events = report["events"]
    fps = 25
    if still is None:
        ff = subprocess.Popen(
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
                "1280x720",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out),
            ],
            stdin=subprocess.PIPE,
        )
    phases = dict(
        approach="Подход",
        lower="Наведение",
        close="Захват",
        lift="Подъём",
        carry="Перенос",
        place="Установка",
        release="Разжим",
        retract="Отвод",
        to_clock="К часам",
        above_button="К часам",
        press="Нажатие часов",
        withdraw="Отвод",
        clear_clock="Отвод",
        home="Возврат к обзору",
    )
    with mj.Renderer(m, 720, 1280) as renderer:
        for t in (
            [still]
            if still is not None
            else np.arange(0, len(q) * dt + speed, speed / fps)
        ):
            d.qpos[:] = q[min(len(q) - 1, max(0, round(t / dt) - 1))]
            mj.mj_forward(m, d)
            im = Image.fromarray(snap(renderer, d, "overview"))
            draw = ImageDraw.Draw(im, "RGBA")
            j = max(0, sum(row["start"] <= t for row in moves) - 1)
            row = moves[j]
            b = chess.Board(report["fen"])
            white = b.turn == (j % 2 == 0)
            ev = next((e for e in events if e["end"] >= t), events[-1])
            label = phases.get(ev["phase"], "")
            num = b.fullmove_number + (j + int(not b.turn)) // 2
            san = str(num) + (". " if white else "... ") + row["san"]
            if t >= len(q) * dt:
                label = "Итог  " + report.get("result", "*")
            draw.rectangle((0, 0, 1280, 60), fill=(14, 24, 34, 235))
            draw.text((22, 12), san, font=title, fill="#ffdc96")
            draw.text((214, 17), label, font=body, fill="white")
            draw.text(
                (1255, 18),
                f"Sorbonne   /   UR10e   /   MuJoCo      {min(t, len(q) * dt):.1f} с      ×{speed:g}",
                anchor="rt",
                font=small,
                fill="white",
            )
            draw.rectangle(
                (0, 715, 1280 * min(1, t / (len(q) * dt)), 719), fill="#ffcf70"
            )
            if still is not None:
                im.save(out)
            else:
                ff.stdin.write(im.tobytes())
    if still is None:
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--speed", type=float, default=2)
    p.add_argument("--still", type=float)
    main(**vars(p.parse_args()))
