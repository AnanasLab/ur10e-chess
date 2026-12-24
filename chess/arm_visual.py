"""Optional render meshes from Sorbonne's robot-visuals.glb.

Call add_visuals(root) after add_arm(root), before compiling the MJCF.
Rebuild with python arm_visual.py /path/to/sorbonne-env/assets/robot-visuals.glb.
"""

import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np

DIR = Path(__file__).with_name("arm_visual")


def convert(source):
    DIR.mkdir(exist_ok=True)
    with open(source, "rb") as f:
        assert f.read(4) == b"glTF"
        f.seek(12)
        n, t = struct.unpack("<II", f.read(8))
        doc = json.loads(f.read(n))
        n, t = struct.unpack("<II", f.read(8))
        buf = f.read(n)

    def array(i):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        assert "byteStride" not in v
        dtype = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        size = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        offset = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(
            buf, dtype, count=size * a["count"], offset=offset
        ).reshape(-1, size)

    parts = []
    for node in doc["nodes"]:
        assert set(node) == {"name", "mesh"}
        for i, p in enumerate(doc["meshes"][node["mesh"]]["primitives"]):
            verts = array(p["attributes"]["POSITION"])
            normals = array(p["attributes"]["NORMAL"])
            faces = array(p["indices"]).reshape(-1, 3).astype("<i4")
            material = doc["materials"][p["material"]]["pbrMetallicRoughness"]
            rgb = np.power(material["baseColorFactor"][:3], 1 / 2.2)
            name = "visual_" + node["name"] + "_" + str(i)
            with (DIR / (name + ".msh")).open("wb") as f:
                f.write(struct.pack("<4i", len(verts), len(normals), 0, len(faces)))
                for a in (verts, normals, faces):
                    f.write(a.tobytes())
            parts.append([node["name"], name, " ".join("%.5g" % x for x in [*rgb, 1])])
    (DIR / "parts.json").write_text(json.dumps(parts, indent=2) + "\n")


def add_visuals(root):
    for body, name, rgba in json.loads((DIR / "parts.json").read_text()):
        node = root.find(f".//body[@name='{body}']")
        collider = node.find(f"geom[@name='{body}']")
        # Keep the surveyed scene's 30 x 70 x 7.5 mm contact boxes visible.
        # The source GLB uses shorter nominal pads (27 x 65 x 7.5 mm).
        if body.endswith("_pad"):
            continue
        collider.set("rgba", "0 0 0 0")
        collider.set("group", "3")
        ET.SubElement(
            root.find("asset"),
            "mesh",
            name=name,
            file=str(DIR / (name + ".msh")),
            inertia="shell",
            maxhullvert="16",
        )
        ET.SubElement(
            node,
            "geom",
            name=name,
            mesh=name,
            type="mesh",
            rgba=rgba,
            mass="0",
            contype="0",
            conaffinity="0",
            group="2",
        )


if __name__ == "__main__":
    import sys

    convert(sys.argv[1])
