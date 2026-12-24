"""Private copy of the stand's code. Heavy geometry, shaders and Gaussian assets stay on Sorbonne."""
from pathlib import Path
import shutil
import sys
import os

ROOT = Path.home() / "sorbonne-sim"
RUN = Path.home() / "chess-play" / "isaac-runtime"


def build():
    RUN.mkdir(parents=True, exist_ok=True)
    for name in ("artifacts", "cache", "source", "tools", "configs"):
        dest = RUN / name
        if not dest.exists():
            dest.symlink_to(ROOT / name, target_is_directory=True)
    out = RUN / "sorbonne"
    shutil.copytree(ROOT / "sorbonne", out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(Path(__file__).with_name("contact.py"), out / "contact.py")
    shutil.copy2(Path(__file__).with_name("geometry.py"), out / "geometry.py")
    path=out / "model.py"
    source=path.read_text()
    old='PIECES = read(ART / "pieces.json")'
    assert source.count(old)==1
    path.write_text(source.replace(old,old+"""
from .geometry import reshape_head
for hull in PIECES["n"]["collision"]:
    hull["vertices"]=reshape_head(hull["vertices"]).tolist()"""))
    path = out / "physx.py"
    s = path.read_text()
    before = '        layer = stage.GetRootLayer()'
    assert s.count(before) == 1
    s = s.replace(before, '        from .contact import clock_joint\n        clock_joint(self)\n'+before)
    s = s.replace('            for j, g in enumerate(shapes(s)):', '''            geoms = list(shapes(s))
            if k == "clock":
                geoms = geoms[:16]
            for j, g in enumerate(geoms):''')
    s = s.replace('        self.material = material("regular", 0.57)', '        self.material = material("regular", 0.5)')
    s = s.replace('        self.pad = material("rubber", 1.1)', '''        self.pad = material("rubber", 1.1)
        pad = X.PhysxMaterialAPI.Apply(self.pad.GetPrim())
        pad.CreateCompliantContactStiffnessAttr(1400.)
        pad.CreateCompliantContactDampingAttr(3.)''')
    s = s.replace('        return dict(\n            objects=states,', '''        from .contact import rocker_state
        rocker_state(self, states)
        return dict(
            objects=states,''')
    s = s.replace("        poses = None", "        trace = []\n        poses = None")
    s = s.replace("            self.tick += 1", """            self.tick += 1
            if self.tick % (self.cfg.physics_hz//15) == 0:
                self.api.update_transformations(False, True, True, False)
                observed = self.state()["objects"]
                trace.append((i,np.stack([v["pose"] for v in observed.values()])))""")
    s = s.replace("        return self.state()\n\n    def state(self):", "        return dict(self.state(), trace=trace)\n\n    def state(self):")
    path.write_text(s)
    path = out / "visual.py"
    s = path.read_text().replace('        yield from dial(specs["clock"]["raised"])','''        for r in dial(specs["clock"]["raised"]):
            if "paddle_" in r["path"]:
                r = dict(r, owner="rocker_mesh")
            yield r''')
    old='                yield dict(r, owner=name, path="/Props/" + name)'
    assert s.count(old)==1
    s=s.replace(old, """                if s["symbol"].lower()=="n":
                    from .geometry import reshape_head
                    r=dict(r,data=reshape_head(r["data"]))
"""+old)
    path.write_text(s)


if __name__ == "__main__":
    build()
