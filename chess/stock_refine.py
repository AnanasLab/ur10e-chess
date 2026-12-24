"""Reacquire parked pieces from current wrist RGB near planned drop locations."""
import cv2
import numpy as np
import table
from scene import a, local, world


def _silhouette(board, xy, z, kind, yaw, origin, scale):
    pose = board @ local(*xy, z, yaw)
    mask = np.zeros((96 * scale, 96 * scale), np.uint8)
    for vertices in table.layers(kind):
        uv = table.project(vertices @ pose[:3, :3].T + pose[:3, 3])
        pixels = np.rint((uv - origin + .5) * scale - .5).astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(pixels), 1)
    return mask


def _measure(rgb, board, hint):
    symbol = hint["symbol"]
    kind = symbol.lower()
    z = float(hint.get("z", -a.THICKNESS))
    xy = np.array([hint["x"], hint["y"]])
    uv = table.project(world(board, [*xy, z]))
    origin = np.rint(uv).astype(int) - 48
    x, y = origin
    # Crop with padding to support near-edge drops. Colours match table.blobs.
    h, w = rgb.shape[:2]
    if not (0 <= uv[0] < w and 0 <= uv[1] < h):
        return None
    patch = np.full((96, 96, 3), 100, np.uint8)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x+96), min(h, y+96)
    patch[y0-y:y1-y, x0-x:x1-x] = rgb[y0:y1, x0:x1]
    red, green, blue = patch.transpose(2, 0, 1)
    foreground = ((red > 125) & (red > blue*1.04) if symbol.isupper()
                  else (red < 63) & (green < 62) & (blue < 70))
    contours = cv2.findContours(foreground.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    observed = np.zeros((96, 96), np.uint8)
    for c in contours:
        if cv2.contourArea(c) >= 100:
            cv2.drawContours(observed, [c], 0, 1, -1)
    if not observed.any():
        return None

    # Compare in a moving window around each projected silhouette. Ignore
    # unrelated objects outside the window. Only current pixels supply a fit.
    scale = 3
    radius = 15 * scale
    image = cv2.resize(observed, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    image = np.pad(image, radius)
    integral = cv2.integral(image)
    best = None
    for yaw in (np.arange(24)*np.pi/12 if kind == 'n' else [0.]):
        shape = _silhouette(board, xy, z, kind, yaw, origin, scale)
        left, top, width, height = cv2.boundingRect(shape)
        pad = 3*scale
        l, t = max(0,left-pad), max(0,top-pad)
        r, b = min(len(shape),left+width+pad), min(len(shape),top+height+pad)
        template = shape[t:b,l:r]
        search = image[t:b+2*radius,l:r+2*radius]
        intersection = np.rint(cv2.matchTemplate(search, template, cv2.TM_CCORR))
        def block(i,j):
            return integral[i:i+2*radius+1,j:j+2*radius+1]
        mass = block(b,r)-block(t,r)-block(b,l)+block(t,l)
        iou = intersection / np.maximum(1., mass + float(template.sum()) - intersection)
        j,i = np.unravel_index(iou.argmax(), iou.shape)
        score = float(iou[j,i])
        if best is None or score > best[0]:
            best = (score, yaw, (np.array([i,j])-radius)/scale)
    score,yaw,shift = best
    if score < .78 or np.max(abs(shift)) >= 15:
        return None
    measured = table.unproject(uv+shift,z,board)[0]
    return dict(symbol=symbol, x=float(measured[0]), y=float(measured[1]), z=z,
                yaw=float(yaw), confidence=score)


def identify(rgb, board, clock, reserved=None):
    """Same schema as table.identify. Hints contain symbol and planned x,y,z in m.

    With reservations only search those locations. A missing RGB fit is omitted.
    Keep the reservation separately for collision avoidance.
    """
    if not reserved:
        return table.identify(rgb,board,clock)
    found = []
    measurements = (_measure(rgb,board,o) for o in reserved)
    for item in sorted((o for o in measurements if o),key=lambda o:-o["confidence"]):
        if all(np.hypot(item["x"]-o["x"],item["y"]-o["y"]) >
               (a.BASE[item["symbol"].lower()]+a.BASE[o["symbol"].lower()])/2 for o in found):
            found.append(item)
    return found
