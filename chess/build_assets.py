"""Rebuild visual STL, contact hulls and inertias. Requires manifold3d, scipy, Pillow."""

from manifold3d import Manifold as M, CrossSection as C

from assets import *
from PIL import Image, ImageDraw, ImageFont
import struct


def font_path(name):
    path = Path("/System/Library/Fonts/Supplemental") / name
    return str(path) if path.exists() else "DejaVuSans-Bold.ttf"


def box(size, xyz=(0, 0, 0)):
    return M.cube(size, center=True).translate(xyz)


def ball(r, xyz, scale=(1, 1, 1)):
    return M.sphere(r, 32).scale(scale).translate(xyz)


def turn(profile):
    return C(
        [[(0, profile[0][0])] + [(r, z) for z, r in profile] + [(0, profile[-1][0])]]
    ).revolve(48)


def foot(r):
    return [
        (0, r - 0.9),
        (0.45, r - 0.24),
        (1.2, r),
        (3.8, r),
        (4.55, r - 0.18),
        (5, r - 0.6),
        (5.4, r - 0.2),
        (6, r - 0.25),
        (7, r - 0.8),
        (8, r - 2),
        (9, r - 4),
        (10, r - 5),
    ]


def body(k):
    if k == "p":
        return turn(
            foot(13.35)
            + [
                (11, 8.35),
                (12, 8.6),
                (13.5, 8.6),
                (14.6, 7.5),
                (16, 6.6),
                (20, 5.5),
                (24, 4.85),
                (26, 4.7),
                (27, 5.2),
                (27.5, 6.8),
                (28.3, 7),
                (29.2, 6.7),
                (30.6, 4.9),
            ]
        ) + ball(7.43, (0, 0, 35.47))
    f = foot(15 if k in "bnr" else 16.5)
    f.extend([(11, 9.3), (12, 9.7), (13.6, 9.7), (15, 8.9)])
    if k == "n":
        base = turn(f + [(16, 9.7), (17, 11.6), (18, 11.9), (19, 11.4)])
        neck = M.batch_hull(
            [
                ball(1, (x, 0, z), scale)
                for x, z, scale in [
                    (0, 19, (10.6, 8, 2)),
                    (3, 27, (8, 6, 4)),
                    (-4, 41, (6, 5, 5)),
                    (-6, 48, (5, 5, 4)),
                ]
            ]
        )
        muzzle = M.batch_hull(
            [
                ball(1, (x, 0, z), scale)
                for x, z, scale in [
                    (-5, 47, (7, 5.5, 5)),
                    (11, 43, (4, 4.1, 4)),
                    (11, 45, (4, 4.1, 3)),
                ]
            ]
        )
        horse = base + neck + muzzle
        for sign in (-1, 1):
            horse += box((5, 2.7, 6), (-6, sign * 3.4, 51))
            horse += ball(1.05, (1, sign * 4.85, 47))
            for z in np.arange(25, 49, 2.1):
                horse += ball(1.5, (-7 - (z - 25) * 0.21, sign * 1.1, z))
        return horse
    if k == "r":
        m = turn(
            f
            + [
                (19, 8.1),
                (26, 7.4),
                (33, 7.4),
                (35, 8.3),
                (36, 9.8),
                (37.3, 9.8),
                (38, 9.1),
                (39, 10.6),
                (41, 11.5),
                (48, 11.5),
            ]
        )
        m -= M.cylinder(6, 7.9, 7.9, 48).translate((0, 0, 43.5))
        for a in range(0, 180, 60):
            m -= box((26, 3.8, 5), (0, 0, 46.7)).rotate((0, 0, a))
        return m
    z = {"b": 32, "q": 39, "k": 43}[k]
    m = turn(
        f
        + [
            (20, 7.2),
            (z - 7, 6),
            (z - 3, 5.8),
            (z - 1, 6.3),
            (z, 9.9),
            (z + 1, 11.1),
            (z + 2, 11),
            (z + 3, 8.8),
            (z + 3.6, 7),
            (z + 4.4, 7.8),
            (z + 5.4, 7.8),
            (z + 6, 6.6),
        ]
    )
    if k == "b":
        head = turn(
            [
                (37.5, 6.4),
                (39, 7.3),
                (41, 8.7),
                (43, 9.4),
                (45, 9.5),
                (47, 9.1),
                (49, 8.3),
                (51, 7.1),
                (53, 5.5),
                (55.5, 3.1),
            ]
        )
        cut = box((16, 23, 1.55)).rotate((0, -34, 0)).translate((6, 0, 51))
        return (m + head + ball(3.35, (0, 0, 56.65))) - cut
    if k == "k":
        return (
            m
            + turn(
                [
                    (48, 6.6),
                    (50, 7.4),
                    (57, 9.2),
                    (63, 10.9),
                    (65, 11),
                    (65.6, 10.5),
                    (65.9, 6.4),
                    (67, 6),
                    (67.5, 4),
                ]
            )
            + box((4.8, 4, 11), (0, 0, 72.5))
            + box((13, 4, 4.6), (0, 0, 72.6))
        )
    crown = turn(
        [(44.5, 6.5), (48, 7.6), (55, 9.6), (59, 11.2), (62, 12.4), (63, 12.4)]
    )
    crown -= M.cylinder(6, 7.8, 10, 48).translate((0, 0, 59))
    for a in range(0, 360, 45):
        crown -= ball(3, (11, 0, 64)).rotate((0, 0, a))
    return m + crown + ball(6, (0, 0, 59)) + ball(3.1, (0, 0, 66.9))


def unpack(m):
    mesh = m.to_mesh()
    return np.array(mesh.vert_properties[:, :3], float), np.array(mesh.tri_verts)


def save(m, name):
    assert not m.is_empty() and m.volume() > 0, name
    v, t = unpack(m)
    with (DIR / (name + ".stl")).open("wb") as out:
        out.write(bytes(80) + struct.pack("<I", len(t)))
        for tri in v[t] * 0.001:
            out.write(struct.pack("<12fH", 0, 0, 0, *tri.ravel(), 0))


def inertia(m):
    # Signed tetrahedral integrals, uniform effective density 620 kg/m³.
    v, t = unpack(m)
    a = v[t] * 0.001
    w = np.linalg.det(a) * 620 / 6
    mass = w.sum()
    r = a.sum(1)
    com = w @ r / (4 * mass)
    second = np.einsum(
        "t,tij->ij", w, (a.transpose(0, 2, 1) @ a + r[:, :, None] * r[:, None, :])
    ) / 20 - mass * np.outer(com, com)
    I = np.eye(3) * np.trace(second) - second
    return dict(
        pos=s(com),
        mass=str(float(mass)),
        fullinertia=s(I[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
    )


def generate():
    data = {}
    for k in HEIGHT:
        m = body(k)
        r = BASE[k] * 1000 / (26.7 if k == "p" else 33 if k in "qk" else 30)
        h = HEIGHT[k] * 1000 / m.bounding_box()[5]
        m = m.scale((r, r, h))
        print(k, m.bounding_box(), len(m.decompose()), m.volume())
        save(m, k)
        collision = []
        edges = {
            "p": [0, 9, 15, 27, 30.5],
            "n": [0, 10, 19, 37, 42, 51, 55],
            "r": [0, 10, 16, 35, 39, 49],
            "b": [0, 10, 16, 31, 38, 53, 61],
            "q": [0, 10, 16, 38, 45, 63, 71],
            "k": [0, 10, 16, 42, 49, 66, 79],
        }[k]
        edges = np.array(edges) * h
        for i, (z, Z) in enumerate(zip(edges, edges[1:])):
            part = m ^ box((100, 100, Z - z), (0, 0, (z + Z) / 2))
            v, t = unpack(part)
            # Decimate contact hull by sampling support directions.
            d, _ = unpack(M.sphere(1, 16))
            pts = v[np.argmax(np.einsum("ij,kj->ik", v, d), axis=0)]
            bottom = v[np.abs(v[:, 2] - v[:, 2].min()) < 1.0e-4]
            pts = np.concatenate((pts, bottom))
            hull = M.hull_points(pts)
            name = f"{k}{i}"
            save(hull, name)
            collision.append(dict(type="mesh", mesh=name))
        if k == "p":
            collision.append(dict(type="sphere", size=".00743", pos="0 0 .03547"))
        data[k] = dict(inertia=inertia(m), collision=collision)
    (DIR / "shapes.json").write_text(json.dumps(data, indent=2))


def clock():
    hull = M.batch_hull(
        [
            ball(7, (x, y, z))
            for x in [-60.5, 60.5]
            for y, z in [(-39.5, 7), (-39.5, 9), (-2.5, 33), (39.5, 33), (39.5, 7)]
        ]
    )
    # Recess under the rocker. Contact mesh excludes the opening.
    save(hull - box((97, 33, 20), (0, 24, 41)), "case")
    save(hull ^ box((150, 110, 32), (0, 0, 16)), "case_lower")
    cap = M.batch_hull(
        [ball(2.4, (x, y, z)) for x in [-43, 43] for y in [-11, 11] for z in [2.4, 8.6]]
    )
    save(cap, "rocker")
    im = Image.new("RGB", (1340, 420), (66, 28, 30))
    d = ImageDraw.Draw(im)
    font = lambda n: ImageFont.truetype(font_path("Arial Bold.ttf"), n)
    d.text((670, 43), "LEAP®", font=font(70), anchor="mm")
    for x, label in [(335, "0:24 20"), (1005, "0:25 04")]:
        d.rounded_rectangle(
            (x - 315, 96, x + 315, 307),
            20,
            fill=(178, 182, 156),
            outline=(24, 19, 21),
            width=10,
        )
        d.text((x, 202), label, fill=(28, 31, 26), font=font(165), anchor="mm")
    im.save(DIR / "ch_display.png")


def board(src):
    im = Image.open(src).convert("RGB").resize((1730, 840))
    # Rotate opposite half to preserve alternating cells. Replace its duplicated ranks.
    top = im.transpose(Image.Transpose.ROTATE_180)
    d = ImageDraw.Draw(top)
    f = ImageFont.truetype(font_path("Arial Rounded Bold.ttf"), 75)
    for i in range(4):
        y = 215 + 178 * i
        for x in [125, 1611]:
            patch = top.crop((x - 38, y - 78, x + 38, y - 43)).resize((76, 92))
            top.paste(patch, (x - 38, y - 46))
            d.text((x, y), str(8 - i), font=f, fill=(80, 60, 44), anchor="mm")
    out = Image.new("RGB", (1730, 1680))
    out.paste(top)
    out.paste(im, (0, 840))
    ImageDraw.Draw(out).line([(0, 840), (1729, 840)], fill=(62, 43, 32), width=3)
    out.save(DIR / "ch_board.png")


if __name__ == "__main__":
    import sys

    board(sys.argv[1] if len(sys.argv) > 1 else DIR / "half-board.jpg")
    clock()
    generate()
