"""Optional RGB verification against projected models in the calibrated view.

No game state is used. Each type is rendered on *every* square. A high
correlation allows a second check of the class and disk translation.
"""

from scene import *
import vision as v
from functools import lru_cache


def chips(rgb, corners):
    h = cv2.getPerspectiveTransform(np.float32(corners), v.CORNERS)
    im = cv2.warpPerspective(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
        np.array([[1, 0, 16], [0, 1, 16], [0, 0, 1]]) @ h,
        (544, 544),
    )
    return np.stack(
        [
            im[j : j + 96, i : i + 96]
            for j in range(0, 512, 64)
            for i in range(0, 512, 64)
        ]
    )


def build_bank():
    bank = []
    kinds = []
    angles = []
    corners = json.loads((HERE / "vision_cal.json").read_text())["board"]
    for k in "pnbrqkPNBRQK":
        fen = "/".join([k * 8] * 8) + " w - - 0 1"
        m, d, r, p = build(fen=fen)
        with mj.Renderer(m, 720, 1280) as renderer:
            for yaw in (
                np.arange(16) * np.pi / 8
                if k.lower() == "n"
                else [0, np.pi / 2]
                if k.lower() in "kb"
                else [np.pi / 2]
            ):
                for name in p:
                    d.joint(name + "_free").qpos[3:] = np.roll(
                        Rotation.from_matrix(
                            (B @ local(0, 0, 0, yaw))[:3, :3]
                        ).as_quat(),
                        1,
                    )
                mj.mj_forward(m, d)
                im = snap(renderer, d)
                bank.append(chips(im, corners))
                kinds.append(k)
                angles.append(yaw)
    np.savez_compressed(HERE / "templates.npz", im=bank, k=kinds, yaw=angles)


@lru_cache(None)
def bank(photo=False):
    with np.load(HERE / ("photo_templates.npz" if photo else "templates.npz")) as z:
        return z["im"], z["k"].tolist(), z["yaw"]


def edges(im):
    g = cv2.GaussianBlur(im.astype("f"), (3, 3), 0.6)
    x = cv2.Sobel(g, -1, 1, 0)
    y = cv2.Sobel(g, -1, 0, 1)
    return np.stack([x, y], 2) / np.sqrt(x * x + y * y + 16**2)[:, :, None]


@lru_cache(maxsize=4096)
def edge_template(j, i, photo):
    return edges(bank(photo)[0][j, i])[21:75, 21:75].copy()


def verify(rgb, det, board=None, photo=False):
    ims, ks, angles = bank(photo)
    from table import project

    corners = (
        det["corners"]
        if board is None
        else project(
            [
                world(board, [*(a.PITCH * [x, y]), 0])
                for x, y in [(-4, -4), (4, -4), (4, 4), (-4, 4)]
            ]
        )
    )
    for i, im in enumerate(chips(rgb, corners)):
        o = det["pieces"].get(v.NAMES[i])
        missing = o is None
        if missing:
            # Empty cells usually have little central edge energy. A strong 3D
            # silhouette match can recover a missed box without chess history.
            if im[26:70, 26:70].std() < 19:
                continue
            o = dict(
                symbol="P" if im[39:57, 39:57].mean() > 115 else "p",
                confidence=0.0,
                yaw=0.0,
            )
        # Only compare same-colour templates. Presence and colour are learned.
        g = edges(im)[10:86, 10:86]
        best = -1
        for j, k in enumerate(ks):
            if k.isupper() != o["symbol"].isupper():
                continue
            t = edge_template(j, i, photo)
            h = cv2.matchTemplate(g, t, cv2.TM_CCORR_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(h)
            if score > best:
                best = score
                idx = j

                def sub(v):
                    return (
                        0.5 * (v[0] - v[2]) / min(-1.0e-6, v[0] + v[2] - 2 * v[1])
                        if len(v) == 3
                        else 0
                    )

                delta = np.array(
                    [
                        x + sub(h[y, x - 1 : x + 2]) - 11,
                        11 - y - sub(h[y - 1 : y + 2, x]),
                    ]
                )
        if missing:
            if best < 0.72:
                continue
            det["pieces"][v.NAMES[i]] = o
        o["match"] = best
        if best < 0.66:
            continue
        o["network"] = o.copy()
        o["symbol"] = ks[idx]
        o["x"], o["y"] = (v.XY[i] + delta / 64) * a.PITCH
        if ks[idx].lower() == "n":
            o["yaw"] = float(angles[idx])
    reconcile_kings(det["pieces"])
    return det


def reconcile_kings(pieces):
    # A legal chess position has exactly one king of each colour. If template
    # overrides break that invariant, keep the unique neural king and revert
    # conflicting promotions to king. No square or move history is assumed.
    for king in "kK":
        neural = {
            s
            for s, o in pieces.items()
            if o.get("network", o)["symbol"] == king and o.get("confidence", 0) > 0
        }
        matched = {s for s, o in pieces.items() if o["symbol"] == king}
        if len(neural) != 1 or len(matched) == 1:
            continue
        for s in matched ^ neural:
            o = pieces[s]
            if "network" in o and o["network"].get("confidence", 0) > 0:
                o["template_symbol"] = o["symbol"]
                o["symbol"] = o["network"]["symbol"]
                if o["symbol"].lower() == "n":
                    o["yaw"] = o["network"]["yaw"]


if __name__ == "__main__":
    build_bank()
