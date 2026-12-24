"""Estimate object positions using image observations and calibrated cameras only."""

import numpy as np, cv2
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation
from data import CORNERS, clock_refs, project, tf, P, SYMS, vertices
from scenes import g, pose

PITCH = np.array([0.04423, 0.04454])


def ray(cam, pt, frame, z=0):
    p = np.atleast_2d(pt)
    T = np.linalg.inv(frame) @ np.array(cam["T_world_cam"])
    d = np.einsum(
        "ij,kj->ki", T[:3, :3] @ np.linalg.inv(cam["K"]), np.c_[p, np.ones(len(p))]
    )
    return T[:3, 3] + d * ((z - T[2, 3]) / d[:, 2])[:, None]


def glyph(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((13, 13), "uint8"))
    y, x = np.mgrid[:420, :432]
    m = (
        (abs(x - 216) < 210)
        & (abs(y - 210) < 204)
        & ((abs(x - 216) > 185) | (abs(y - 210) > 185))
    )
    v = ink[m].astype("f")
    return v / (np.linalg.norm(v) + 1e-8)


REF = glyph(cv2.resize(cv2.imread(str(P / "photo_wood.jpg"))[:, :, ::-1], (432, 420)))


def from_masks(views):
    obs = []
    candidates = []
    for cam, rgb, det in views:
        found = [d for d in det if d["name"] == "board"]
        if not found:
            continue
        m = max(found, key=lambda o: o["score"])["mask"].astype("uint8")
        cont = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        if not cont:
            continue
        p = max(cont, key=cv2.contourArea)[:, 0]
        p = p[
            (p[:, 0] > 1)
            & (p[:, 1] > 1)
            & (p[:, 0] < m.shape[1] - 2)
            & (p[:, 1] < m.shape[0] - 2)
        ]
        if len(p) < 10:
            continue
        xy = ray(cam, p, g.plane, 0.03)[:, :2]
        xy = xy[:: max(1, len(xy) // 400)]
        (x, y), (w, h), angle = cv2.minAreaRect(xy.astype("f"))
        obs.append((xy, cam, rgb))
        candidates.extend([[x, y, np.deg2rad(angle + i * 90)] for i in range(4)])
    if not obs:
        raise ValueError("board_not_visible")

    def err(p, xy):
        x, y, a = p
        c, s = np.cos(a), np.sin(a)
        v = np.einsum("ij,jk->ik", xy - [x, y], [[c, -s], [s, c]])
        delta = abs(v) - [0.216, 0.20975]
        return np.linalg.norm(delta.clip(0), axis=1) + np.minimum(delta.max(1), 0)

    def error(p):
        return np.concatenate(
            [np.sort(abs(err(p, q)))[: max(8, int(0.72 * len(q)))] for q, _, _ in obs]
        )

    # Fit on the common plane, allow masked or truncated parts of the boundary.
    starts = sorted(candidates, key=lambda p: np.median(error(p)))[:4]
    fits = []
    for p in starts:
        q = least_squares(error, p, loss="soft_l1", f_scale=0.001, max_nfev=35).x
        for a in [q[2], q[2] + np.pi, q[2] + np.pi / 2, q[2] - np.pi / 2]:
            B = g.plane @ pose(*q[:2], 0.03, a)
            vals = []
            for _, cam, rgb in obs:
                uv = project(cam, B, CORNERS)
                if uv is None:
                    continue
                H = cv2.getPerspectiveTransform(
                    uv.astype("f"), np.float32([[0, 0], [431, 0], [431, 419], [0, 419]])
                )
                vals.append(
                    float(
                        np.einsum(
                            "i,i", glyph(cv2.warpPerspective(rgb, H, (432, 420))), REF
                        )
                    )
                )
            if vals:
                fits.append((max(vals) - 8 * np.median(error([*q[:2], a])), B))
    if not fits:
        raise ValueError("orientation_unobserved")
    return max(fits, key=lambda row: row[0])[1]


def board(views):
    # The metric rectangle seeds the native-resolution grid fit. If masks
    # contain a false foreground, long measured edges are a second set of seeds.
    import sys

    sys.path.insert(0, str(P))
    import vision

    try:
        first = from_masks(views)
    except ValueError:
        first = None
    grid = np.c_[
        np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (4 * PITCH), np.zeros(4)
    ]

    def refine(B, cam, rgb):
        uv = project(cam, B, grid)
        if uv is None or (uv < 0).any() or (uv >= rgb.shape[1::-1]).any():
            return None
        try:
            H = vision.locate(rgb, uv)
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            return None
        q = vision.project(np.linalg.inv(H), vision.CORNERS)
        xy = ray(cam, q, g.plane, 0.03)[:, :2]
        dx = xy[1] + xy[2] - xy[0] - xy[3]
        T = g.plane @ pose(*xy.mean(0), 0.03, np.arctan2(dx[1], dx[0]))
        best = None
        for rot in [0, np.pi / 2, np.pi, -np.pi / 2]:
            D = T @ pose(a=rot)
            uv = project(cam, D, CORNERS)
            if uv is None:
                continue
            W = cv2.getPerspectiveTransform(
                uv.astype("f"), np.float32([[0, 0], [431, 0], [431, 419], [0, 419]])
            )
            im = cv2.warpPerspective(rgb, W, (432, 420))
            score = float(np.einsum("i,i", glyph(im), REF))
            if best is None or score > best[0]:
                best = score, D
        return best

    best = None
    for cam, rgb, _ in sorted(views, key=lambda row: row[0].get("camera") != "wrist"):
        if first is not None:
            got = refine(first, cam, rgb)
            if got is not None and (best is None or got[0] > best[0]):
                best = got
        if best is not None and best[0] > 0.65:
            break
        lines = cv2.createLineSegmentDetector().detect(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        )[0]
        if lines is None:
            continue
        pts = ray(cam, lines.reshape(-1, 2), g.plane, 0.03).reshape(-1, 2, 3)
        lines_world = []
        for p, q in pts[:, :, :2]:
            v = q - p
            d = np.linalg.norm(v)
            if min(abs(d - 0.4325), abs(d - 0.42)) < 0.014:
                lines_world.append((p, q, v / d))
        for p, q, v in lines_world:
            for sign in [-1, 1]:
                for parity, half in enumerate([0.210, 0.21625]):
                    xy = (p + q) / 2 + sign * half * np.array([-v[1], v[0]])
                    guess = g.plane @ pose(
                        *xy, 0.03, np.arctan2(v[1], v[0]) + parity * np.pi / 2
                    )
                    got = refine(guess, cam, rgb)
                    if got is not None and (best is None or got[0] > best[0]):
                        best = got
        if best is not None and best[0] > 0.65:
            break
    if best is not None:
        return best[1]
    if first is not None:
        return first
    raise ValueError("board_unobserved")


def clock(meas, B):
    if not meas:
        raise ValueError("clock_not_visible")
    refs = clock_refs()
    xyz = np.array([ray(cam, p[3:11], g.plane, 0).mean(0) for cam, p, s in meas]).mean(
        0
    )

    def residual(q):
        C = g.plane @ pose(*q)
        rows = []
        for cam, p, _ in meas:
            uv = project(cam, C, refs)
            rows.extend((uv - p[3:11]).ravel() if uv is not None else np.full(16, 1e5))
        return np.array(rows)

    seeds = [[*xyz[:2], 0, a] for a in [0, np.pi / 2, np.pi, -np.pi / 2]]
    for cam, p, _ in meas:
        ok, rv, t = cv2.solvePnP(
            refs.astype("float64"),
            p[3:11].astype("float64"),
            np.array(cam["K"]),
            None,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if ok:
            tcam = np.eye(4)
            tcam[:3, 3] = t.ravel()
            tcam[:3, :3] = cv2.Rodrigues(rv)[0]
            local = np.linalg.inv(g.plane) @ cam["T_world_cam"] @ tcam
            seeds.append([*local[:3, 3], np.arctan2(local[1, 0], local[0, 0])])
    seeds = sorted(seeds, key=lambda q: np.median(abs(residual(q))))[:3]
    r = min(
        [
            least_squares(residual, q, loss="soft_l1", f_scale=3, max_nfev=100)
            for q in seeds
        ],
        key=lambda r: r.cost,
    )
    C = g.plane @ pose(*r.x)
    st = np.mean([s for _, _, s in meas], axis=0)
    state = int(st.argmax())
    if state == 1:
        raise ValueError("clock_in_transition")
    # Upper contact is on the side opposite the depressed end.
    sign = -1 if state == 2 else 1
    pts = np.array([ray(cam, p[11:13], C, 0.048) for cam, p, _ in meas]).mean(0)
    # Solve contact by triangulation when multiple views are available.
    worldpts = []
    for k in range(2):
        M = []
        v = []
        for cam, p, _ in meas:
            T = np.asarray(cam["T_world_cam"])
            d = T[:3, :3] @ np.linalg.solve(cam["K"], [*p[k + 11], 1])
            d /= np.linalg.norm(d)
            A = np.eye(3) - np.outer(d, d)
            M.append(A)
            v.append(A @ T[:3, 3])
        if np.linalg.cond(np.sum(M, axis=0)) < 1e4:
            pt = np.linalg.solve(np.sum(M, axis=0), np.sum(v, axis=0))
        else:
            pt = (C @ [*pts[k], 1])[:3]
        worldpts.append(pt)
    near = int(np.argmin(np.linalg.norm(worldpts, axis=1)))
    white_near = np.linalg.norm((B @ pose(0, -0.155))[:3, 3]) < np.linalg.norm(
        (B @ pose(0, 0.155))[:3, 3]
    )
    active = int(sign > 0)
    # The calibrated press primitive measures DEPTH from the neutral rocker
    # midplane, with its TCP 28 mm off centre. The measured ends at ±36 mm
    # identify the raised side and its height, but are not themselves TCP goals.
    press = np.mean(worldpts, axis=0) + (2 * active - 1) * 0.028 * C[:3, 0]
    return dict(
        C=C,
        pressed=["left", "", "right"][state],
        white_turn=bool(white_near if active == near else not white_near),
        point=press,
        contacts_world=worldpts,
    )


def stereo_rocker(frames, wide, B):
    """Fit the physical paddle inside the network's clock boxes at native resolution."""
    import real_clock
    ims={};cals={}
    for (cam,im),objects in zip(frames,wide):
        name=cam['camera']
        if name not in ('wrist','shoulder_down'):continue
        candidates=[o for o in objects if o['name']=='clock']
        if not candidates:continue
        a,b,c,d=max(candidates,key=lambda o:o['score'])['box']
        h,w=im.shape[:2];pad=max(4,int(.18*max(c-a,d-b)))
        u,v=max(0,a-pad),max(0,b-pad);x,y=min(w,c+pad),min(h,d+pad)
        if x<=u or y<=v:continue
        # The component uses undistorted pixels and the exact principal point of this crop.
        K=np.array(cam['K'],float);K[0,2]-=u;K[1,2]-=v
        ims[name]=im[v:y,u:x]
        cals[name]=dict(K=K,D=np.zeros(5),T=cam['T_world_cam'])
    if len(ims)!=2:return None
    try:
        m=real_clock.measure(ims['wrist'],ims['shoulder_down'],cals,g.plane)
    except (ValueError,cv2.error,np.linalg.LinAlgError):return None
    if m['pressed'] not in ('left','right'):return None
    p=np.asarray(m['corners_world']);n=B[:3,2]
    x=p[:2].mean(0)-p[2:].mean(0);x-=n*(x@n);x/=np.linalg.norm(x)
    C=np.eye(4);C[:3,:3]=np.c_[x,np.cross(n,x),n]
    C[:3,3]=p.mean(0)-C[:3,:3]@[0,.024,.048]
    raised='right' if m['pressed']=='left' else 'left'
    white_near=np.linalg.norm((B@pose(0,-.155))[:3,3])<np.linalg.norm((B@pose(0,.155))[:3,3])
    return dict(C=C,pressed=m['pressed'],white_turn=bool(white_near if raised==real_clock.near_pad(m) else not white_near),point=real_clock.pad_target(m,C,raised),contacts_world=[p[2:].mean(0),p[:2].mean(0)],clock_method='stereo_rocker')


def table_instances(d):
    """Partition measured bases by support surface. Parts of the solid housing cannot be tabletop stock."""
    C=d.get('C');stock=[];conflicts=[]
    if C is not None:
        v=vertices('leap/housing')
        bottom=v[v[:,2]<=v[:,2].min()+.003,:2]
        footprint=cv2.convexHull(np.asarray(bottom,dtype=np.float32))
        T=np.linalg.inv(C)@d['B']
    for o in d['stock']:
        if o['z']==0:
            # An unassigned object on the printed rim remains a planning obstacle.
            d['reserved'].append(o);continue
        if C is not None:
            p=T@[o['x'],o['y'],o['z'],1]
            if cv2.pointPolygonTest(footprint,tuple(map(float,p[:2])),False)>=0 and p[2]<v[:,2].max():
                conflicts.append(o);continue
        stock.append(o)
    d['stock']=stock
    d['housing_overlaps']=conflicts


def fuse(views, B):
    groups = []
    for cam, det in views:
        rows = []
        for o in det:
            pt = o["points"][0]
            xy = ray(cam, [pt], B)[0, :2]
            support = 0.0 if (abs(xy) < [0.21625, 0.21]).all() else -0.03
            xy = ray(cam, [pt], B, support)[0, :2]
            direction = np.diff(
                ray(cam, o["points"][1:3], B, support + 0.048)[:, :2], axis=0
            )[0]
            rows.append((xy, support, o["probs"][:12], direction, o["score"], cam, o))
        if not rows:
            continue
        dist = np.array(
            [
                [
                    np.linalg.norm(a[0] - np.mean([v[0] for v in group], axis=0))
                    + 0.4 * abs(a[1] - group[0][1])
                    for group in groups
                ]
                for a in rows
            ]
        )
        unmatched = set(range(len(rows)))
        if groups:
            i, k = linear_sum_assignment(
                np.hstack([dist, np.full((len(rows), len(rows)), 0.021)])
            )
            for a, b in zip(i, k):
                if b < len(groups):
                    groups[b].append(rows[a])
                    unmatched.discard(a)
        groups.extend([rows[i]] for i in sorted(unmatched))
    pieces = {}
    stock = []
    duplicates = []
    merged = []
    clashes = []
    for group in groups:
        w = np.array([v[4] for v in group])
        w /= w.sum()
        xy = sum(v[0] * r for v, r in zip(group, w))
        dist = sum(v[2] * r for v, r in zip(group, w))
        dr = sum(v[3] * r for v, r in zip(group, w))
        sym = SYMS[dist.argmax()]
        angle = float(np.arctan2(dr[1], dr[0]))
        # Multiple sources supervise the same physical point. A full box has a
        # correlated bias when a body is occluded; retain the independently predicted base.
        if any("full" in v[6] for v in group):
            verts = vertices("metric/" + sym.lower())
            verts = verts[:: max(1, len(verts) // 600)]

            def residual(q):
                t = B @ pose(q[0], q[1], group[0][1], q[2] if len(q) > 2 else angle)
                rows = []
                for weight, v in zip(w, group):
                    cam, o = v[5:]
                    uv = project(cam, t, [[0, 0, 0]])
                    if uv is None:
                        continue
                    err = list((uv[0] - o["points"][0]) * weight**0.5)
                    if "full" in o:
                        proj = project(cam, t, verts)
                        if proj is not None:
                            err.extend(
                                0.25
                                * weight**0.5
                                * (np.r_[proj.min(0), proj.max(0)] - o["full"])
                            )
                    if sym.lower() == "n":
                        head = project(cam, t, [[-0.01, 0, 0.048], [0.016, 0, 0.048]])
                        if head is not None:
                            err.extend(
                                (0.7 * weight**0.5 * (head - o["points"][1:3])).ravel()
                            )
                    rows.extend(err)
                return rows

            q = np.r_[xy, angle] if sym.lower() == "n" else xy
            fit = least_squares(residual, q, loss="soft_l1", f_scale=2, max_nfev=20)
            xy = fit.x[:2]
            if len(fit.x) > 2:
                angle = float(fit.x[2])
        o = dict(
            x=float(xy[0]),
            y=float(xy[1]),
            z=group[0][1],
            yaw=angle,
            symbol=sym,
            probs=dist.tolist(),
            views=len(group),
            evidence=[(v[5].get("camera",""),v[6].get("name"),v[6].get("refiner_class")) for v in group],
        )
        ij = np.rint(xy / PITCH + 3.5).astype(int)
        if o["z"] or (ij < 0).any() or (ij > 7).any():
            stock.append(o)
            continue
        sq = chr(97 + ij[0]) + str(ij[1] + 1)
        if sq in pieces:
            other = pieces[sq]
            gap = np.linalg.norm(xy - [other["x"], other["y"]])
            # Distinct upright bases cannot be closer than the smallest base
            # diameter (26.7 mm for two pawns). This handles a second mask
            # covering a different part of a tall piece on the same square.
            if gap < .0267 and other["symbol"].isupper() == sym.isupper():
                merged.append(dict(square=sq, gap_m=float(gap)))
            else:
                duplicates.append(sq)
                clashes.append(dict(square=sq, gap_m=float(gap), a=[other["symbol"],other["x"],other["y"],max(other["probs"])],
                                    b=[sym,o["x"],o["y"],max(o["probs"])]))
        if sq not in pieces or max(o["probs"]) > max(pieces[sq]["probs"]):
            pieces[sq] = o
    return dict(B=B, pieces=pieces, stock=stock, reserved=[], duplicates=duplicates, merged=merged, clashes=clashes)
