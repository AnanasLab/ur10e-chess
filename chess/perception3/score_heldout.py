"""Measure the learned cascade on held-out scenes, in mm and degrees."""

import argparse, json, time, collections
from pathlib import Path
import numpy as np, cv2
from engine import Engine
from data import read, clock_refs
from scenes import pose
from turn_view import knight_measurement


def pct(v):
    return (
        None
        if not v
        else dict(n=len(v), median=float(np.median(v)), p95=float(np.percentile(v, 95)))
    )


def deg(a):
    return abs(float(np.rad2deg(np.arctan2(np.sin(a), np.cos(a)))))


def run(root, out, device, weights=None):
    w = weights or root / "weights"
    model = Engine(w / "A/checkpoint_best_total.pth", w / "B.pt", device)
    scenes = collections.defaultdict(dict)
    source = root / "rig-test" if (root / "rig-test/complete").is_file() else root
    for f in sorted(source.glob("batch-*.jsonl.gz")):
        for j in read(f):
            if j["scene"] % 10 == 1:
                scenes[j["scene"]][j["view"]] = j
    if not scenes:
        raise ValueError("no test scenes")
    rows = []
    for sid, g in scenes.items():
        views = []
        j = g["aligned"]
        B = np.array(j["T_world_board"])
        C = np.array(j["T_world_clock"])
        for v in ["aligned", "shoulder_down", "left", "right"]:
            spec = g[v]
            im = cv2.imread(spec["output"])
            calibration = {k: spec[k] for k in ["camera", "size", "K", "T_world_cam"]}
            views.append((calibration, im[:, :, ::-1].copy()))
        t = time.monotonic()
        r = dict(scene=sid)
        focus=g.get("close",{}).get("target")
        r["close_knight_expected"]=any(focus is not None and o.get("square")==focus and o["symbol"].lower()=="n" for o in j["pieces"])
        rows.append(r)
        try:
            d = model.observe(views)
            r["runtime_s"] = time.monotonic() - t
            delta = np.linalg.inv(B) @ d["B"]
            r["board_mm"] = float(1000 * np.linalg.norm(delta[:3, 3]))
            r["board_deg"] = deg(np.arctan2(delta[1, 0], delta[0, 0]))
            ex = {o["square"]: o for o in j["pieces"] if o["square"]}
            got = d["pieces"]
            r["wrong"] = {
                s: [ex.get(s, {}).get("symbol"), got.get(s, {}).get("symbol")]
                for s in sorted(set(ex) | set(got))
                if ex.get(s, {}).get("symbol") != got.get(s, {}).get("symbol")
            }
            r["piece_mm"] = []
            r["knight_deg"] = []
            for sq in sorted(set(ex) & set(got)):
                if sq in r["wrong"]:
                    continue
                meas = got[sq]
                T = np.array(ex[sq]["T"])
                G = d["B"] @ pose(meas["x"], meas["y"], meas["z"], meas["yaw"])
                r["piece_mm"].append(float(1000 * np.linalg.norm(G[:3, 3] - T[:3, 3])))
                if meas["symbol"].lower() == "n":
                    q = np.linalg.inv(T) @ G
                    r["knight_deg"].append(deg(np.arctan2(q[1, 0], q[0, 0])))
            r["clock"] = d.get("pressed", d.get("clock_error"))
            expected = (
                "right"
                if j["tilt"] > 0
                else "left"
                if j["tilt"] < 0
                else "clock_in_transition"
            )
            r["clock_state_ok"] = r["clock"] == expected
            if "C" in d:
                r["clock_case_mm"] = float(
                    1000 * np.linalg.norm(C[:3, 3] - d["C"][:3, 3])
                )
            if r["clock_state_ok"] and j["tilt"] and "point" in d:
                tilt=j["tilt"]
                midpoint=np.array([.008*np.sin(tilt),.024,.03991+.008*np.cos(tilt)])
                required=midpoint+[-.028*np.sign(tilt),0.,0.]
                offset=(np.linalg.inv(C)@[*d["point"],1.])[:3]-required
                r["press_error_mm"]=float(1000*np.linalg.norm(offset))
                r["press_height_error_mm"]=float(abs(1000*offset[2]))
            close=g.get("close")
            if close is not None:
                sq=close.get("target")
                if sq in ex and ex[sq]["symbol"].lower()=="n":
                    r["close_target"]=sq
                    if sq in got:
                        xy=np.array([got[sq]["x"],got[sq]["y"]])
                        cal={k:close[k] for k in ["camera","size","K","T_world_cam"]}
                        im=cv2.imread(close["output"])[:,:,::-1].copy()
                        close_pose = knight_measurement(model, cal, im, d["B"], xy)
                        G = d["B"] @ pose(close_pose["x"], close_pose["y"], 0, close_pose["yaw"])
                        err = np.linalg.inv(ex[sq]["T"]) @ G
                        angle = np.arctan2(err[1, 0], err[0, 0])
                        r["close_heading_deg"] = deg(2 * angle) / 2
                        r["close_base_mm"] = float(1000 * np.linalg.norm(err[:3, 3]))
        except (ValueError, RuntimeError, cv2.error) as e:
            r["error"] = str(e)
        scored = [x for x in rows if "wrong" in x]
        report = dict(
            scenes=len(rows),
            render_version=j.get("arm_render","calibrated_link_poses" if source != root else "unversioned_training_render"),
            intended=len(scenes),
            exact=sum(x["wrong"] == {} for x in scored),
            clock_correct=sum(x.get("clock_state_ok", False) for x in rows),
            exact_position_and_clock=sum(x.get("wrong")=={} and x.get("clock_state_ok",False) for x in rows),
            expected_close_knights=sum(x.get("close_knight_expected",False) for x in rows),
            board_mm=pct([x["board_mm"] for x in scored]),
            piece_mm=pct([v for x in scored for v in x["piece_mm"]]),
            knight_deg=pct([v for x in scored for v in x["knight_deg"]]),
            clock_case_mm=pct([x["clock_case_mm"] for x in rows if "clock_case_mm" in x]),
            press_error_mm=pct([x["press_error_mm"] for x in rows if "press_error_mm" in x]),
            press_height_error_mm=pct([x["press_height_error_mm"] for x in rows if "press_height_error_mm" in x]),
            close_heading_deg=pct([x["close_heading_deg"] for x in rows if "close_heading_deg" in x]),
            close_base_mm=pct([x["close_base_mm"] for x in rows if "close_base_mm" in x]),
            runtime_s=pct([x["runtime_s"] for x in scored]),
            rows=rows,
        )
        out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    run(a.root, a.out, a.device, a.weights)
