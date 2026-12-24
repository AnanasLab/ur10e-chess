"""Draw the decision inputs from the log on the actual camera exposure."""

import numpy as np
from PIL import Image, ImageDraw
from scene import a, world
from table import project
from replay import font


def annotate(image, obs):
    x0, y0 = 365, 42
    im = image.crop((x0, y0, x0 + 624, y0 + 624)).resize(
        (1248, 1248), Image.Resampling.LANCZOS
    )
    draw = ImageDraw.Draw(im)
    B = np.array(obs["board_pose"])

    def px(uv):
        return tuple((np.asarray(uv) - [x0, y0]) * 2)

    corners = [px(p) for p in obs["corners"]]
    draw.line(corners + [corners[0]], fill="#55e1bd", width=3)
    face = font(31, True)
    for o in [*obs["pieces"].values(), *obs["stock"]]:
        k = o["symbol"]
        z = o.get("z", 0)

        def point(dx, dy):
            return px(project(world(B, [o["x"] + dx, o["y"] + dy, z])))

        col = "#57ebc4" if z == 0 else "#ffbf52"
        r = a.BASE[k.lower()] / 2
        ring = [
            point(r * np.cos(t), r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 41)
        ]
        draw.line(ring, fill=col, width=3)
        x, y = point(0, 0)
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=col, outline="black")
        if k.lower() == "n":
            draw.line(
                [(x, y), point(0.023 * np.cos(o["yaw"]), 0.023 * np.sin(o["yaw"]))],
                fill="#ff6787",
                width=6,
            )
        draw.text(
            (x + 14, y + 15),
            k,
            anchor="mm",
            font=face,
            fill="white" if k.isupper() else "#121923",
            stroke_width=3,
            stroke_fill="#121923" if k.isupper() else "white",
        )
    return im


if __name__ == "__main__":
    import sys, json
    from pathlib import Path

    root = Path(sys.argv[1])
    i = int(sys.argv[2])
    obs = json.loads((root / "run.json").read_text())["observations"][i]
    annotate(Image.open(root / f"view-{obs['ply']:03}.png").convert("RGB"), obs).save(
        sys.argv[3]
    )
