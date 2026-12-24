"""Collision envelopes for the measured set, in metres."""

from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
import assets as a

V2 = a.DIR.parent / "variable/v2"
HEIGHT = a.mm(43, 55, 63, 48, 83, 97)
RADIUS = a.mm(13.35, 17.4, 15.5, 15, 18, 18)


@lru_cache(None)
def bands(k):
    # Clip every triangle at each slice plane. The knight's axis is
    # unoriented. Cover the two possible muzzle directions in each slice.
    tri = np.fromfile(V2 / "metric" / f"{k}.stl", offset=84, dtype="3f,(3,3)f,u2")[
        "f1"
    ].astype(float)
    tri[:, :, 2] *= HEIGHT[k] / tri[:, :, 2].max()
    p = tri.reshape(-1, 3)
    q = np.roll(tri, 1, axis=1).reshape(-1, 3)
    out = []
    for lo in np.arange(0, HEIGHT[k], 0.006):
        hi = min(lo + 0.006, HEIGHT[k])
        pts = [p[(p[:, 2] >= lo) & (p[:, 2] <= hi)]]
        for z in (lo, hi):
            mask = (p[:, 2] < z) & (q[:, 2] > z) | (p[:, 2] > z) & (q[:, 2] < z)
            x, y = p[mask], q[mask]
            pts.append(x + (y - x) * ((z - x[:, 2]) / (y[:, 2] - x[:, 2]))[:, None])
        v = np.vstack(pts)
        if k == "n":
            v = np.vstack((v, v * [-1., -1., 1.]))
        out.append((lo,hi,np.linalg.norm(v[:,:2],axis=1).max(),v[ConvexHull(v).vertices] if k=="n" else None))
    return out


def piece(root, name, symbol, T, obstacle):
    b = ET.SubElement(a.node(root, "worldbody"), "body", name=name, **a.pose(T))
    if not obstacle:
        ET.SubElement(b, "freejoint", name=name + "_free")
    for i, (lo, hi, r, hull) in enumerate(bands(symbol.lower())):
        # Physical neighbours need room for the monitored 3 mm tracking
        # tolerance and registration. Never inflate the intended grasp.
        if hull is not None:
            mesh=f"knight_band_{i}"
            asset=a.node(root,"asset")
            if asset.find(f"mesh[@name='{mesh}']") is None:
                ET.SubElement(asset,"mesh",name=mesh,vertex=a.s(hull.ravel()))
            a.solid(b,name=f"{name}_{i}",type="mesh",mesh=mesh,margin=".005" if obstacle else "0")
            continue
        a.solid(
            b,
            name=f"{name}_{i}",
            type="cylinder",
            size=a.s([r, (hi - lo) / 2]),
            pos=a.s([0, 0, (hi + lo) / 2]),
            margin=".005" if obstacle else "0",
        )


def clock(root, T):
    src = ET.parse(V2 / "leap/clock.xml")
    b = src.find("worldbody/body")
    b.attrib.update(a.pose(T))
    for parent in b.iter("body"):
        for g in parent.findall("geom"):
            if g.get("group") != "3":
                parent.remove(g)
    for mesh in src.findall("asset/mesh"):
        if mesh.get("vertex"):
            a.node(root, "asset").append(mesh)
    a.node(root, "worldbody").append(b)
