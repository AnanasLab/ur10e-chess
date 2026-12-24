from metrics import *
from movie import visual, font
from PIL import Image, ImageDraw
import subprocess

m = visual()
for n in range(m.ngeom):
    if m.body(m.geom_bodyid[n]).name.startswith("wrist_"):
        m.geom_rgba[n, 3] = 0
d = mj.MjData(m)
renderer = mj.Renderer(m, height=552, width=700)
out = subprocess.Popen(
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
        "1480x820",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(S / "comparison.mp4"),
    ],
    stdin=subprocess.PIPE,
)
for i in [0, 18]:
    sides = []
    for name in ["latchCross", "latchFast"]:
        r = records(name)[i]
        trace = np.load(W / f"{name}{i:02}.npy")
        seq = phases(name, r)
        sides.append((trace, seq, np.cumsum([t for k, t in seq])))
    end = max(v[-1] for _, _, v in sides)
    prev = [None, None]
    images = [None, None]
    for t in np.arange(0, end + 1.6, 0.08):
        im = Image.new("RGB", (1480, 820), "#101924")
        g = ImageDraw.Draw(im)

        def label(x, y, s, size=25, color="#edf3fa", bold=False):
            g.text((x, y), s, font=font(size, bold), fill=color)

        label(
            28,
            18,
            ("1.Nf3    /    Обычный ход" if i == 0 else "10.dxe4    /    Взятие"),
            35,
            bold=True,
        )
        label(982, 28, "Симуляция    ·    скорость показа ×2", 24)
        for n, (trace, seq, times) in enumerate(sides):
            x = 28 + 724 * n
            color = ["#92b9ef", "#63dfc0"][n]
            label(x, 82, ["Исходный вариант", "Ускоренный вариант"][n], 29, color, True)
            label(x + 550, 82, f"{min(t,times[-1]):.1f} с", 30, color, True)
            k = np.searchsorted(times, t, side="right")
            idx = int(np.clip(round((t - times[1]) * 25), 0, len(trace) - 1))
            if idx != prev[n]:
                d.qpos[:] = trace[idx]
                mj.mj_forward(m, d)
                renderer.update_scene(d, camera="wide")
                images[n] = Image.fromarray(renderer.render())
                prev[n] = idx
            im.paste(images[n], (x, 130))
            g.rectangle((x, 696, x + 699, 703), fill="#344355")
            g.rectangle(
                (x, 696, x + int(699 * min(t, times[-1]) / end), 703), fill=color
            )
            phase = seq[k][0] if k < len(seq) else "Готово"
            if (
                n
                and k < len(seq)
                and (phase == "К часам" or (phase == "Подход" and k == 2))
            ):
                phase += " с настройкой захвата"
            label(x, 714, phase, 26, color, True)
            label(x + 496, 716, f"Всего {times[-1]:.2f} с", 24)
        label(
            28,
            775,
            "Время включает зрение, план и движение до возврата в обзор. Рендеринг исключён. Часть звеньев скрыта.",
            21,
            "#b3c2d1",
        )
        out.stdin.write(im.tobytes())
out.stdin.close()
assert out.wait() == 0
renderer.close()
