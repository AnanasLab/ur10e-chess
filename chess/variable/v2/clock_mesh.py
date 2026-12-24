"""LEAP visual geometry, mm. Origin on table, +Y towards rear edge."""

from sculpt import M, save, Path, np
from PIL import Image, ImageDraw, ImageFont

D = Path(__file__).parent / "leap"
D.mkdir(exist_ok=True)


def rounded(w, d, h, r, b):
    # Independent plan radius and rim fillet.
    layers = []
    u = np.linspace(0, np.pi / 2, 13)
    for sign in [-1, 1]:
        for a in u:
            z = sign * (h / 2 - b + b * np.sin(a))
            rr = r - b + b * np.cos(a)
            layers.extend(
                (x * (w / 2 - r) + rr * np.cos(t), y * (d / 2 - r) + rr * np.sin(t), z)
                for x, y, q in [(1, 1, 0), (-1, 1, 1), (-1, -1, 2), (1, -1, 3)]
                for t in u + q * np.pi / 2
            )
    return M.hull_points(np.array(layers))


def top(y):
    return (
        39
        + 0.52 * np.minimum(y, 0)
        - 0.52 * np.maximum(0, 10 - abs(y)) ** 2 / 40
        + 3 * np.clip((y - 1) / 13, 0, 1) ** 2 * (3 - 2 * np.clip((y - 1) / 13, 0, 1))
    )


def body(upper):
    # Warp in physical units so that the outer edge roundover remains smooth.
    h = 7 if upper else 30
    a = rounded(
        140 if upper else 139.6, 93 if upper else 92.6, h, 20, 2.4 if upper else 2.8
    )

    def f(p):
        x, y, z = p.T.copy()
        t = z / h + 0.5
        p[:, 2] = top(y) - 7 + 7 * t if upper else (top(y) - 7.35) * t
        p[:, 0] *= 1 - 0.038 * (y / 46.5) ** 2 - (0 if upper else 0.025 * (1 - t))
        return p

    return a.refine_to_length(2).warp_batch(f)


def front(m, x, y, z):
    return (
        m.translate((x, y, z))
        .rotate((np.degrees(np.arctan(0.52)), 0, 0))
        .translate((0, -21, 28.08))
    )


well = rounded(96, 31.7, 34, 5, 1.3).translate((0, 24, 45))
# The depressed end meets the surround at z=45 mm. Roll the outer lip
# down into the back deck, leaving clearance for both tilted states.
rim = M.batch_hull(
    [
        rounded(w, d, 1, r, 0.42).translate((0, 24, z - 0.5))
        for w, d, r, z in [
            (115, 42, 10, 37),
            (112, 40, 9, 42),
            (108, 37.5, 8, 44),
            (104, 35, 7, 44.85),
            (101, 34, 6, 45),
        ]
    ]
)
lid = (body(True) + rim) - well
for x in [-27, 27]:
    lid -= front(rounded(51.5, 20, 7, 1.6, 0.6), x, 0, 1.5)
for x in [-32, 0, 32]:
    lid -= front(rounded(12.6, 8.3, 5, 1.7, 0.5), x, -17.5, 1.4)
save("housing", (body(False) - well).simplify(0.034), D)
save("lid", lid.simplify(0.028), D)


def bend(p):
    x, y, z = p.T.copy()
    p[:, 2] = z + 1.6 * (x / 46) ** 2 + 0.15 * (1 - (y / 14) ** 2)
    return p


cap = rounded(92, 28.4, 13.6, 4, 1.35).refine_to_length(1.3).warp_batch(bend)
save("paddle", cap.simplify(0.018), D)
save("key", rounded(11.9, 7.6, 3, 1.5, 0.9), D)
save("glass", rounded(50.7, 19.3, 0.55, 1.35, 0.2), D)


# LCD strokes, including smaller seconds. The oblique view washes out the contrast.
def lcd(label, name):
    im = Image.new("RGB", (1014, 386), (110, 110, 93))
    d = ImageDraw.Draw(im)

    def digit(x, y, w, h, n):
        t = w * 0.26

        def bar(x0, y0, x1, y1):
            u = np.array([x1 - x0, y1 - y0], float)
            u /= np.linalg.norm(u)
            v = u[::-1] * [1, -1]
            a = np.array([x0, y0]) + u * 3
            b = np.array([x1, y1]) - u * 3
            pts = [
                a,
                a + (u + v) * t / 2,
                b + (-u + v) * t / 2,
                b,
                b - (u + v) * t / 2,
                a + (u - v) * t / 2,
            ]
            d.polygon(
                [(float(px + 0.065 * (y + h - py)), float(py)) for px, py in pts],
                fill=(22, 25, 22) if on else (107, 107, 91),
            )

        for i, (a, b, c, e) in enumerate(
            [
                (0, 0, 1, 0),
                (1, 0, 1, 0.5),
                (1, 0.5, 1, 1),
                (0, 1, 1, 1),
                (0, 0.5, 0, 1),
                (0, 0, 0, 0.5),
                (0, 0.5, 1, 0.5),
            ]
        ):
            on = (
                "abcdefg"[i]
                in [
                    "abcdef",
                    "bc",
                    "abdeg",
                    "abcdg",
                    "bcfg",
                    "acdfg",
                    "acdefg",
                    "abc",
                    "abcdefg",
                    "abcdfg",
                ][int(n)]
            )
            bar(x + w * a, y + h * b, x + w * c, y + h * e)

    for i, x in enumerate([52, 304, 501, 696, 855]):
        digit(
            x,
            58 if i < 3 else 139,
            126 if i < 3 else 98,
            271 if i < 3 else 190,
            label[i],
        )
    for y in [143, 255]:
        d.ellipse((227, y, 254, y + 27), fill=(43, 42, 37))
    d.text((756, 50), "bonus", fill=(59, 60, 55), font=ImageFont.load_default(size=38))
    im.save(D / name)


lcd("02419", "left.png")
lcd("02504", "right.png")
