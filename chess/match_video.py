"""Side-by-side replay of measured articulation and the last actual policy image."""

from replay import camera, font
from scene import *
from PIL import Image, ImageDraw
import argparse, subprocess, chess


def main(path, out, speed, still, labels=False):
    report = json.loads((path / "run.json").read_text())
    tr = np.load(path / "trace.npz")
    q = tr["q"]
    dt = float(tr["dt"])
    m, d, r, _ = build(report["seed"], report["fen"], visual=True)
    camera(m)
    m.opt.enableflags = 0
    m.cam_fovy[m.camera("overview").id] = 45
    initial_ply = chess.Board(report["fen"]).ply()
    moves = report["moves"]
    events = report["events"]
    fps = 20
    duration = len(q) * dt
    large = font(37, True)
    body = font(23)
    small = font(18)
    medium = font(26, True)
    from overlay import annotate

    views = []
    for o in report["observations"]:
        with Image.open(path / f"view-{o['ply']:03}.png") as src:
            im = src.convert("RGB")
            im = annotate(im, o) if labels else im.crop((366, 64, 938, 636))
            views.append(im.resize((454, 454), Image.Resampling.LANCZOS))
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
                "1440x810",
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
    starts = np.array([v["start"] for v in moves])
    ends = np.array([v["end"] for v in events])
    with mj.Renderer(m, 700, 932) as renderer:
        for t in (
            [still]
            if still is not None
            else np.arange(0, duration + 2 * speed, speed / fps)
        ):
            d.qpos[:] = q[min(len(q) - 1, max(0, round(t / dt) - 1))]
            mj.mj_forward(m, d)
            im = Image.new("RGB", (1440, 810), "#121e29")
            draw = ImageDraw.Draw(im)
            im.paste(Image.fromarray(snap(renderer, d, "overview")), (0, 88))
            j = max(0, int(np.searchsorted(starts, t)) - 1)
            row = moves[j]
            end = t >= duration
            ev = events[min(len(events) - 1, int(np.searchsorted(ends, t)))]
            label = phases.get(ev["phase"], "")
            num = (initial_ply + j) // 2 + 1
            san = (
                str(num) + (". " if (initial_ply + j) % 2 == 0 else "... ") + row["san"]
            )
            if end:
                label = (
                    "Мат    " + report["result"]
                    if report["termination"] == "Termination.CHECKMATE"
                    else report["result"]
                    if report["complete"]
                    else "Конец фрагмента"
                )
            draw.text((28, 20), san, font=large, fill="#ffdb8d")
            draw.text((250, 29), label, font=medium, fill="white")
            draw.text(
                (1410, 32),
                f"Sorbonne    /    UR10e    /    MuJoCo          {min(t, duration):.1f} с          ×{speed:g}",
                anchor="rt",
                font=body,
                fill="white",
            )
            idx = min(j + int(end), len(views) - 1)
            im.paste(views[idx], (958, 144))
            draw.text(
                (958, 101),
                (
                    "Камера запястья и распознавание"
                    if labels
                    else "Последний кадр с камеры запястья"
                ),
                font=body,
                fill="white",
            )
            o = report["observations"][idx]
            side = "белые" if o["pressed"] == "right" else "чёрные"
            draw.text(
                (958, 620),
                (
                    ("Игра завершена" if report["complete"] else "Ход выполнен")
                    if end
                    else "Ходят " + side
                ),
                font=medium,
                fill="#ffdb8d",
            )
            draw.text(
                (958, 666),
                f"На доске фигур    {len(o['pieces'])}      /      Полуход    {j + 1} из {len(moves)}",
                font=small,
                fill="white",
            )
            draw.text(
                (958, 704),
                "Источник хода    "
                + ("сценарий" if row["source"] == "script" else row["source"]),
                font=small,
                fill="white",
            )
            draw.text(
                (958, 742),
                "Рендер камеры    "
                + ("Blender Cycles" if report["photo"] else "MuJoCo"),
                font=small,
                fill="white",
            )
            draw.rectangle((0, 804, 1440 * min(1, t / duration), 809), fill="#ffcf70")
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
    p.add_argument("--speed", type=float, default=10)
    p.add_argument("--still", type=float)
    p.add_argument("--labels", action="store_true")
    main(**vars(p.parse_args()))
