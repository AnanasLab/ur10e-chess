"""Find the wooden border in RGB before the subpixel checker intersection fit."""

import json, cv2, numpy as np
from vision import HERE, locate, project, CORNERS


def initial(rgb):
    cal = json.loads((HERE / "vision_cal.json").read_text())
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    wood = ((red > 100) & (red - blue > 15) & (green > 65)).astype("uint8")
    wood = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    candidates = sorted(
        cv2.findContours(wood, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        key=cv2.contourArea,
        reverse=True,
    )
    for contour in candidates[:4]:
        if cv2.contourArea(contour) < 20000:
            continue
        hull = cv2.convexHull(contour)
        q = cv2.approxPolyDP(hull, 0.026 * cv2.arcLength(hull, True), True).reshape(
            -1, 2
        )
        if len(q) != 4:
            continue
        # The observed playing side fixes the 90-degree ambiguity. Estimate
        # translation and rotation afresh. Dimensions are measured in metres.
        reference = np.array(cal["board"])
        ref = reference - reference.mean(0)
        q = min(
            [np.roll(p, i, 0) for p in (q, q[::-1]) for i in range(4)],
            key=lambda p: np.linalg.norm(p - p.mean(0) - ref),
        )
        half = np.array([0.21625, 0.210])
        field = np.array(cal["pitch"]) * 4
        signs = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        h = cv2.getPerspectiveTransform(np.float32(signs * half), np.float32(q))
        grid = project(h, signs * field)
        # Within the local search basin keep the calibrated seed for repeatability.
        # The image-based saddle fit runs in both cases.
        if np.max(np.linalg.norm(grid - reference, axis=1)) > 8:
            cal["board"] = grid.tolist()
        return cal
    return cal


if __name__ == "__main__":
    rows = []
    for file in [
        "evidence/cameras/live2.png",
        "evidence/budapest/view-000.png",
        "evidence/budapest/view-016.png",
    ]:
        im = cv2.imread(str(HERE / file))[:, :, ::-1]
        ref = project(np.linalg.inv(locate(im, initial(im)["board"])), CORNERS)
        for angle in [-20, -10, 0, 10, 20]:
            for dx, dy in [(-75, 18), (0, 0), (65, 25)]:
                A = cv2.getRotationMatrix2D(tuple(ref.mean(0).astype(float)), angle, 1)
                A[:, 2] += [dx, dy]
                rgb = cv2.warpAffine(im, A, (1280, 720))
                try:
                    found = project(
                        np.linalg.inv(locate(rgb, initial(rgb)["board"])), CORNERS
                    )
                    err = float(
                        np.linalg.norm(
                            found - (ref @ A[:, :2].T + A[:, 2]), axis=1
                        ).max()
                    )
                except ValueError:
                    err = None
                rows.append(
                    dict(file=file, angle=angle, dx=dx, dy=dy, max_corner_px=err)
                )
    print(
        len(rows),
        sum(r["max_corner_px"] is not None and r["max_corner_px"] < 5 for r in rows),
    )
    (HERE / "evidence/board-shifts.json").write_text(json.dumps(rows, indent=2))
