"""Measure off-board objects in the calibrated wrist image, in board coordinates."""

from scene import *
from functools import lru_cache
import itertools
import envelopes as env

T = np.array(L["camera"]["T"])
F = 360 / np.tan(np.deg2rad(57.9 / 2))
PP = np.array([639.5, 359.5])


def project(p):
    q = np.einsum("...i,ij->...j", np.asarray(p) - T[:3, 3], T[:3, :3])
    return F * q[..., :2] / q[..., 2:3] + PP


def unproject(uv, h, board):
    ray = (
        np.c_[(np.atleast_2d(uv) - PP) / F, np.ones(len(np.atleast_2d(uv)))]
        @ T[:3, :3].T
    )
    p = T[:3, 3] + ray * ((h + (board[:3, 3] - T[:3, 3]) @ N) / (ray @ N))[:, None]
    return ((p - board[:3, 3]) @ board[:3, :3])[:, :2]


def clock_pose(rgb, board):
    red, green, blue = rgb.astype(float).transpose(2, 0, 1)
    mask = ((red > green * 1.48) & (red > blue * 1.15) & (red > 22)).astype("uint8")
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = [cv2.minAreaRect(c) for c in contours if cv2.contourArea(c) > 1800]
    rect = min(rects, key=lambda r: abs(max(r[1]) - 112) + abs(min(r[1]) - 75))
    corners = unproject(cv2.boxPoints(rect), -0.009, board)
    edges = np.roll(corners, -1, 0) - corners
    x = edges[np.linalg.norm(edges, axis=1).argmax()]
    x *= np.sign(x[1])
    return board @ local(*corners.mean(0), -a.THICKNESS, np.arctan2(x[1], x[0]))


def support():
    g = next(g for g in arm.MODEL["world"] if g["name"] == "working_surface")
    return (
        np.array(g["p"]),
        Rotation.from_quat(g["q"]).as_matrix(),
        np.array(g["size"][:2]) / 2,
    )


def rect_dist(p, half):
    d = np.abs(p) - half
    return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(axis=-1), 0)


def parking(board, clock, stock, k, origin, excluded=(), placement_views=None):
    # Sample the surveyed tabletop. Require an observable resting spot with a
    # 25 mm edge gap. Prefer the shortest carry among those available.
    center, R, half = support()
    u, v = np.meshgrid(*[np.arange(-h, h, 0.005) for h in half])
    pts = (
        np.einsum("ij,kj->ik", np.c_[u.ravel(), v.ravel(), np.full(u.size, 0.0025)], R)
        + center
    )
    p = np.einsum("ij,jk->ik", pts - board[:3, 3], board[:3, :3])[:, :2]
    pc = np.einsum("ij,jk->ik", pts - clock[:3, 3], clock[:3, :3])[:, :2]
    rad = env.RADIUS[k.lower()]
    gap = rad + 0.025
    ok = (rect_dist(p, [0.21625, 0.210]) >= gap) & (
        rect_dist(pc, [.070, .0465]) >= gap
    )
    ok &= np.minimum(half[0] - abs(u.ravel()), half[1] - abs(v.ravel())) >= gap
    # Signed rank axis toward the robot base, independent of piece colour.
    near = -np.sign(board[:3, 1] @ board[:3, 3])
    clock_file = board[:3, 0] @ (clock[:3, 3] - board[:3, 3])
    ok &= (abs(p[:, 0]) >= .21625 + gap)
    ok &= (near * p[:, 1] >= rad) & (near * p[:, 1] <= .210 - rad)
    for point in excluded:
        ok &= np.linalg.norm(p - point, axis=1) >= 0.010
    for o in stock:
        ok &= (
            np.linalg.norm(p - [o["x"], o["y"]], axis=1)
            >= gap + env.RADIUS[o["symbol"].lower()]
        )
    if placement_views is None:
        for h in (0, env.HEIGHT[k.lower()]):
            x, y = project(pts + h * N).T
            ok &= ((x > 35) & (x < 1245) & (y > 35) & (y < 685) & ~((y > 505) & (abs(x - 640) < 200)))
    else:
        seen = np.zeros(len(pts),bool)
        for cam, distance in placement_views:
            K=np.asarray(cam['K']);T=np.asarray(cam['T_world_cam'])
            visible=np.ones(len(pts),bool)
            for h in (0, env.HEIGHT[k.lower()]):
                xyz=np.einsum('ij,jk->ik',pts+h*N-T[:3,3],T[:3,:3])
                uv=np.einsum('ij,kj->ik',xyz,K)
                z=uv[:,2];xy=np.rint(uv[:,:2]/np.maximum(z[:,None],1e-6)).astype(np.int64)
                w=distance.shape[1];hh=distance.shape[0];x,y=xy.T
                inside=(z>.005)&(x>=0)&(x<w)&(y>=0)&(y<hh)
                margin=rad*max(K[0,0],K[1,1])/np.maximum(z,1e-6)
                visible &= inside & (distance[y.clip(0,hh-1),x.clip(0,w-1)]>=margin)
            seen |= visible
        ok &= seen
    if not ok.any():
        raise RuntimeError("Нет свободного видимого места сбоку на своей половине")
    # Test candidates in distance order against the original fixture hulls.
    # Sample the path too, so no spot beyond a panel is reached through it.
    arm_test = probe()
    candidates = p[ok]
    order = np.lexsort((np.linalg.norm(candidates-origin, axis=1), candidates[:,0]*clock_file > 0))
    for dest in candidates[order]:
        if arm_test(board, origin, dest, k.lower()):
            return dest
    raise RuntimeError("No collision-free parking approach")


@lru_cache(None)
def probe():
    root = arm.add_arm(ET.Element("mujoco"))
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(m)
    r = arm.Arm(m, d, N)

    def feasible(board, origin, dest, k):
        yaw = np.arctan2(board[1, 0], board[0, 0])
        gap = a.WIDTH[k] + 0.009
        path = [(*dest, z) for z in np.linspace(a.GRASP[k] - a.THICKNESS, 0.12, 8)]
        path.extend([(*p, a.GRASP[k] + 0.035) for p in np.linspace(origin, dest, 15)])
        for point in path:
            try:
                r.reset(world(board, point), yaw, gap, Q)
            except ValueError:
                return False
            if d.ncon:
                return False
        return True

    return feasible


def polygon(board, half, z):
    return np.rint(
        project(
            [
                world(board, [i * half[0], j * half[1], z])
                for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            ]
        )
    ).astype("int32")


def blobs(rgb, board, clock):
    center, R, half = support()
    t = np.eye(4)
    t[:3, :3] = R
    t[:3, 3] = center
    mask = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, polygon(t, half - 0.02, 0), 1)
    for z in [-0.03, 0]:
        cv2.fillConvexPoly(mask, polygon(board, [0.222, 0.216], z), 0)
    for z in [0, 0.054]:
        cv2.fillConvexPoly(mask, polygon(clock, a.CLOCK_SIZE[:2] / 2 + 0.009, z), 0)
    mask[510:, 440:840] = 0
    red, g, b = rgb.astype(float).transpose(2, 0, 1)
    for white, sel in [
        (True, (red > 125) & (red > b * 1.04)),
        (False, (red < 63) & (b < 70) & (g < 62)),
    ]:
        binary = (mask * sel).astype("uint8")
        for c in cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
            0
        ]:
            x, y, w, h = cv2.boundingRect(c)
            if 16 <= w <= 75 and 16 <= h <= 75 and cv2.contourArea(c) > 235:
                yield white, c.reshape(-1, 2), binary


@lru_cache(None)
def layers(k):
    # Project measured mesh sections. Keep the individual sections so that the
    # taper and head overhang survive silhouette matching.
    import struct

    def read(path):
        with open(path, "rb") as f:
            f.seek(80)
            n = struct.unpack("<I", f.read(4))[0]
            return np.unique(
                np.fromfile(
                    f, dtype=[("n", "3f"), ("p", "(3,3)f"), ("a", "u2")], count=n
                )["p"].reshape(-1, 3),
                axis=0,
            )

    parts = [read(f) for f in sorted(a.DIR.glob(k + "[0-9].stl"))]
    if k == "p":
        from scipy.spatial import ConvexHull

        v = read(a.DIR / "p.stl")
        v = v[v[:, 2] > 0.028]
        parts.append(v[ConvexHull(v).vertices])
    return parts


def subpixel_iou(target, uv, center):
    # At wrist resolution a one-pixel contour change can swap similar pieces.
    # Resolve close classes at quarter-pixel precision, allowing a small shift
    # for pixel rounding. This comparison does not move the fitted pickup point.
    high = cv2.resize(target, (400, 400), interpolation=cv2.INTER_NEAREST)
    shape = np.zeros_like(high)
    for p in uv:
        polygon = np.rint((p - center + 50) * 4 + 1.5).astype("int32")
        cv2.fillConvexPoly(shape, cv2.convexHull(polygon), 1)
    overlap = round(
        float(cv2.matchTemplate(np.pad(high, 10), shape, cv2.TM_CCORR).max())
    )
    return overlap / max(1, int(high.sum()) + int(shape.sum()) - overlap)


def identify(rgb, board, clock, known=None):
    out = []
    for white, c, mask in blobs(rgb, board, clock):
        center = np.rint((c.min(0) + c.max(0)) / 2).astype(int)
        base = unproject(center, -0.009, board)[0]
        candidates = {}
        target = np.zeros((100, 100), np.uint8)
        cv2.fillPoly(target, [c - center + 50], 1)
        for k in "pnbrqk":
            sym = k.upper() if white else k
            if known is not None and sym not in known:
                continue
            for yaw in np.arange(24) * np.pi / 12 if k == "n" else [0]:
                pos = base.copy()
                for _ in range(2):
                    t = board @ local(*pos, -a.THICKNESS, yaw)
                    uv = [project(v @ t[:3, :3].T + t[:3, 3]) for v in layers(k)]
                    allp = np.vstack(uv)
                    mid = (allp.min(0) + allp.max(0)) / 2
                    if _ == 0:
                        pos += (
                            unproject(center, -0.009, board)[0]
                            - unproject(mid, -0.009, board)[0]
                        )
                shape = np.zeros_like(target)
                for p in uv:
                    cv2.fillConvexPoly(
                        shape,
                        cv2.convexHull(np.rint(p - center + 50).astype("int32")),
                        1,
                    )
                score = (target & shape).sum() / max(1, (target | shape).sum())
                if sym not in candidates or score > candidates[sym][0]["confidence"]:
                    candidates[sym] = (
                        dict(
                            symbol=sym,
                            x=pos[0],
                            y=pos[1],
                            yaw=yaw,
                            confidence=score,
                            z=-a.THICKNESS,
                        ),
                        uv,
                    )
        if not candidates:
            continue
        top = max(o["confidence"] for o, _ in candidates.values())
        near = [
            (o, uv)
            for o, uv in candidates.values()
            if o["confidence"] > 0.78 and top - o["confidence"] < 0.04
        ]
        if near:
            best = (
                near[0]
                if len(near) == 1
                else max(near, key=lambda pair: subpixel_iou(target, pair[1], center))
            )
            out.append(best[0])
    return out
