from common import *
from PIL import Image, ImageDraw
from replay import font
import subprocess

name = sys.argv[1]
metrics = json.loads((D / "metrics.json").read_text())
assert metrics["completed"] == 66 and metrics["frames"] == 67
im = Image.new("RGB", (1600, 900), "#101924")
g = ImageDraw.Draw(im)


def text(x, y, s, n=26, c="#edf3fa", bold=False):
    g.text((x, y), s, font=font(n, bold), fill=c)


text(38, 34, "33…Qe2+     /     Гукеш сдался", 42, bold=True)
im.paste(
    Image.open(W / f"{name}66-wrist.jpg").crop((310, 60, 1060, 590)).resize((975, 689)),
    (38, 123),
)
text(1054, 161, "0–1", 70, "#65deca", True)
text(1054, 284, "66 полуходов", 36, bold=True)
text(1054, 350, f"{metrics['grips']} переносов фигур")
text(1054, 405, f"Доска без ошибок на {metrics['exact']} из 67 кадров")
text(1054, 460, f"Очередь верна на {metrics['turn']} из 67 кадров")
text(1054, 545, f"Среднее время     {metrics['all']['mean']:.1f} с", 28, "#65deca")
text(1054, 599, "Включены зрение, план и движение.", 21)
text(1054, 633, "Время рендера исключено.", 21)
text(
    38,
    842,
    "Последний обзорный кадр Cycles. Экспериментальная версия в симуляции. На реальном роботе не запускалась.",
    22,
    "#acbdce",
)
im.save(W / "end.png")
subprocess.run(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-loop",
        "1",
        "-framerate",
        "25",
        "-i",
        str(W / "end.png"),
        "-t",
        "4",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        str(W / "end.mp4"),
    ],
    check=True,
)
paths = [W / f"{name}-clip{i:02}.mp4" for i in range(66)] + [W / "end.mp4"]
(W / "concat.txt").write_text("".join(f"file '{p.name}'\n" for p in paths))
subprocess.run(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(W / "concat.txt"),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(D / "game12.mp4"),
    ],
    check=True,
)
