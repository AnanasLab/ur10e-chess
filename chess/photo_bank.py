"""Generate class references in the Cycles camera, without any board layout prior."""

from scene import *
import photo, templates, vision


def canonical(rgb):
    f = 360 / np.tan(np.deg2rad(57.9 / 2))
    pinhole = np.array([[f, 0, 639.5], [0, f, 359.5], [0, 0, 1]])
    return cv2.warpPerspective(
        rgb, pinhole @ np.linalg.inv(L["camera"]["K"]), (1280, 720)
    )


def main():
    m, d, _, p = build()
    job = photo.state(m, d, p, "")
    corners = json.loads((HERE / "vision_cal.json").read_text())["board"]
    ims = []
    ks = []
    ys = []
    with photo.Worker(samples=4) as worker:
        for k in "pnbrqkPNBRQK":
            for yaw in (
                np.arange(12) * np.pi / 6
                if k.lower() == "n"
                else [0, np.pi / 2]
                if k.lower() in "kb"
                else [np.pi / 2]
            ):
                job["pieces"] = [
                    dict(symbol=k, T=(B @ local(*xy(s), 0, yaw)).tolist())
                    for s in vision.NAMES
                ]
                rgb = canonical(worker.frame(job))
                ims.append(templates.chips(rgb, corners))
                ks.append(k)
                ys.append(yaw)
                print(k, yaw, flush=True)
    np.savez_compressed(HERE / "photo_templates.npz", im=ims, k=ks, yaw=ys)


if __name__ == "__main__":
    main()
