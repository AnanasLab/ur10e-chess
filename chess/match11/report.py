from verify import read
from common import *
import csv, collections, base64, io, zipfile
from PIL import Image


def stats(v):
    v = np.asarray(v, float)
    if not len(v):
        return {}
    return dict(
        n=len(v),
        mean=v.mean(),
        median=np.median(v),
        p95=np.percentile(v, 95),
        max=v.max(),
        sum=v.sum(),
    )


def result(name, checks):
    data = read(name)
    ok = [r for r in data if r.get("ok")]
    assert len(checks) == len(ok)
    result = dict(
        name=name,
        completed=len(ok),
        rotated_transfers=sum(bool(v) for r in ok for v in r.get("rotations", [])),
        correct_moves=sum(not r["wrong"] and not r["bad"] for r in ok),
        clock_switches=sum(r["clock_ok"] for r in ok),
        contact_moves=sum(bool(r["contacts"]) for r in ok),
        frames=len(data),
        exact=sum(r.get("vision") == {} for r in data),
        wrong_squares=sum(len(r.get("vision", {})) for r in data),
        turn=sum(bool(r.get("turn")) for r in data),
        live_exact=sum(r.get("live") == {} for r in data),
        live_wrong_squares=sum(len(r.get("live", {})) for r in data),
    )
    for k in ["vision_s", "plan_s", "sim_s", "render_s", "physics_wall", "peak_N"]:
        result[k] = stats([r[k] for r in ok])
    for k in ["placement_mm", "errors_mm", "gap_error_mm"]:
        result[k] = stats([x for r in checks for x in r[k]])
    result["interruptions"] = (
        len(read(name + "-interruptions"))
        if (D / (name + "-interruptions.jsonl")).exists()
        else 0
    )
    result["max_home_rad"] = max(r["home_error_rad"] for r in checks)
    result["grips"] = sum(len(r["grips"]) for r in checks)
    result["missing_pad_samples"] = sum(g[2] for r in checks for g in r["grips"])
    result["hold_samples"] = sum(g[1] for r in checks for g in r["grips"])
    result["early"] = [r["i"] + 1 for r in ok if r.get("early")]
    result["offset_moves"] = sum(
        any(np.linalg.norm(v) > 0.01 for v in r.get("offset_mm", [])) for r in ok
    )
    result["rejected_paths"] = sum(len(r.get("rejections", [])) for r in ok)
    rows = []
    for r, c in zip(ok, checks):
        i = r["i"]
        assert i == c["i"]
        total = r["vision_s"] + r["plan_s"] + r["sim_s"]
        rows.append(
            dict(
                ply=i + 1,
                move=str(i // 2 + 1) + ("..." if i % 2 else ".") + r["san"],
                kind=c["kind"],
                pickup_deg=json.dumps(r["angles"]),
                rotation_deg=json.dumps(r.get("rotations", [0] * len(r["angles"]))),
                peak_N=r["peak_N"],
                vision_errors=len(r["vision"]),
                clock_ok=int(r["clock_ok"]),
                vision_s=r["vision_s"],
                plan_s=r["plan_s"],
                motion_s=r["sim_s"],
                estimated_s=total,
                render_s=r["render_s"],
                physics_wall_s=r["physics_wall"],
                max_placement_mm=max(c["placement_mm"]),
                grips=len(c["grips"]),
                rejected_paths=len(r["rejections"]),
                early_contact=int(bool(r["early"])),
                baseline_wrong_squares=len(r["live"]),
            )
        )
    for group in ["all", "ordinary", "capture", "castle", "white", "black"]:
        sel = [
            r
            for r in rows
            if group in ("all", r["kind"], "white" if r["ply"] % 2 else "black")
        ]
        result[group] = stats([r["estimated_s"] for r in sel])
    with (D / "moves.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
            )
    (D / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return rows


def gallery(name, rows):
    data = read(name)
    items = []
    for i, r in enumerate(data):
        tag = f"{name}{i:02}"
        images = []
        for cam in ["wrist", "shoulder_down"]:
            im = Image.open(W / f"{tag}-{cam}.jpg")
            im.thumbnail((1040, 620))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=89)
            images.append(
                "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            )
        items.append(
            dict(
                images=images,
                row=rows[i] if i < len(rows) else None,
                errors=r.get("vision"),
                live=r.get("live"),
                turn=r.get("turn"),
            )
        )
    (D / "frames.html").write_text(
        (D / "viewer.html.in")
        .read_text()
        .replace("DATA_HERE", json.dumps(items, ensure_ascii=False))
    )


def archive(name):
    with zipfile.ZipFile(
        D / "replay.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=4
    ) as z:
        for i, r in enumerate(read(name)):
            for p in W.glob(f"{name}{i:02}.*"):
                if p.suffix in [".plan", ".json", ".npy"]:
                    z.write(p, p.name)
            for p in W.glob(f"{name}{i:02}-*.jpg"):
                z.write(p, p.name)
        for p in [
            D / "game.pgn",
            D / "tracking.jsonl",
            D / "latch11-interruptions.jsonl",
            D / "latchFull-interruptions.jsonl",
            D / (name + ".jsonl"),
            D / "verified.jsonl",
            D / "metrics.json",
            D / "moves.csv",
        ]:
            z.write(p, p.name)


if __name__ == "__main__":
    name = sys.argv[1]
    rows = result(name, read("verified"))
    gallery(name, rows)
    archive(name)
