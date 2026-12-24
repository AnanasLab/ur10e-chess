"""Plan from measurements. Check the returned UR path against all Sorbonne colliders."""

from scene import *
import envelopes as env
from motion import clearance
from players import tasks

cal = json.loads((HERE / "live/pre.json").read_text())["table"]


def transfers(b, move, d):
    B = d["B"]
    for seen, s, dst, z in tasks(b, move, d, B, d["C"]):
        yield one(d, seen, s, dst, z)


def one(d, seen, s, dst, z):
    B = d["B"]
    o = seen[s]
    k = o["symbol"].lower()
    src = np.array([o["x"], o["y"]])
    sz = o.get("z", 0.0)
    yaw = o.get("yaw", 0.0)
    h, _ = clearance(
        src, dst, k, {i: v for i, v in seen.items() if i != s}, measured=True
    )
    return (
        dict(
            kind="transfer",
            B=B,
            src=world(B, [*src, sz]),
            dst=world(B, [*dst, z]),
            sz=sz,
            dz=z,
            high=max(h, 0.019),
            yaw=yaw,
            symbol=o["symbol"],
            width=a.WIDTH[k],
            grasp=a.GRASP[k],
        ),
        seen,
        s,
        dst,
        z,
    )


def button(d):
    return dict(kind="press", B=d["B"], point=d["point"])


def audit(plan, d, seen=None, s=None):
    root = ET.fromstring('<mujoco><compiler angle="radian"/></mujoco>')
    arm.add_arm(root)
    a.add_board(root, d["B"])
    env.clock(root, d["C"])
    if seen is None:
        seen = {
            **d["pieces"],
            **{
                "table" + str(i): o
                for i, o in enumerate(d["stock"] + d.get("reserved", []))
            },
        }
    names = {}
    positions = {}
    for i, (key, o) in enumerate(seen.items()):
        name = "obj" + str(i)
        names[name] = key
        t = d["B"] @ local(o["x"], o["y"], o.get("z", 0), o.get("yaw", 0))
        positions[name] = t
        env.piece(root, name, o["symbol"], t, key != s)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(m)
    data.joint("clock_tilt").qpos[0] = 0.0751 if d["pressed"] == "right" else -0.0751
    robot = {m.body(b["name"]).id for b in arm.MODEL["bodies"]}
    j = plan["job"]
    counter = 0
    moving = next((k for k in names if names[k] == s), None)

    def tcp():
        mj.mj_kinematics(m, data)
        body = data.body("tcp")
        t = np.eye(4)
        t[:3, :3] = body.xmat.reshape(3, 3)
        t[:3, 3] = body.xpos
        return t

    # The pads start around the just-released piece. During vertical
    # extraction check its actual surface, as on a standalone withdrawal.
    departing = None
    if "depart_from" in j:
        departing = min(
            positions,
            key=lambda key: np.linalg.norm(positions[key][:3, 3] - j["depart_from"]),
        )
        if np.linalg.norm(positions[departing][:3, 3] - j["depart_from"]) > 0.004:
            raise ValueError("Missing released piece")
    held = None
    for i, e in enumerate(plan["edges"]):
        phase = e["phase"]
        qs = e["q"]
        for n, q in enumerate(qs):
            for b in arm.LINKS:
                data.joint(b["joint"]).qpos[0] = q[b["index"]]
            if moving:
                t = positions[moving].copy()
                if phase in ("lift", "carry", "place"):
                    tool = tcp()
                    if held is None:
                        held = np.linalg.inv(tool) @ t
                    t = tool @ held
                if phase in ("withdraw", "home"):
                    rot = Rotation.from_rotvec(d["B"][:3,2]*np.deg2rad(j.get("turn_deg",0))).as_matrix()
                    t[:3,3] = j["dst"] + rot @ (t[:3,3]-j["src"])
                    t[:3,:3] = rot @ t[:3,:3]
                data.joint(moving + "_free").qpos[:] = np.r_[
                    t[:3, 3], np.roll(Rotation.from_matrix(t[:3, :3]).as_quat(), 1)
                ]
            pres = [e["pre"]]
            if n == 0 and i == 0:
                previous = plan.get("initial_gap")
                if previous is None:
                    pres = range(0, 221, 2)
                else:
                    lo, hi = sorted((previous, e["pre"]))
                    pres = range(lo, hi + 1)
            if moving and phase in ("lift", "carry", "place"):
                pres = [e["pre"], j["close"], max(j["open"], e["pre"] - 5)]
            if moving and (
                (n == 0 and phase in ("lift", "withdraw", "place"))
                or (phase == "place" and n == len(qs) - 1)
            ):
                pres = range(j["open"], j["close"] + 1)
            if phase == "high" and n == len(qs) - 1:
                lo, hi = sorted((e["pre"], 218))
                pres = range(lo, hi + 1)
            for pre in pres:
                for b in arm.FINGERS:
                    data.joint(b["joint"]).qpos[0] = cal[pre]["angle_rad"] * b["ratio"]
                mj.mj_fwdPosition(m, data)
                counter += 1
                for ci, (u, v) in enumerate(data.contact.geom):
                    if m.geom_bodyid[v] in robot:
                        u, v = v, u
                    other = m.body(m.geom_bodyid[v]).name
                    if m.geom_bodyid[u] in robot:
                        pad = m.geom(u).name in arm.PAD_NAMES
                        if (
                            pad
                            and other == departing
                            and phase in ("inspect", "lower", "high")
                            and data.contact.dist[ci] > 0
                        ):
                            # Only while vertically above the previous release.
                            delta = data.body("tcp").xpos - np.asarray(e["start"][:3])
                            if np.linalg.norm(delta @ d["B"][:3, :2]) < 0.001:
                                continue
                        if (
                            pad
                            and moving
                            and other == moving
                            and phase in ("lower", "lift", "carry", "place", "withdraw")
                        ):
                            continue
                        if (
                            pad
                            and phase == "press"
                            and m.body(m.geom_bodyid[v]).name == "rocker"
                        ):
                            continue
                        raise ValueError(
                            f"Контакт {phase} {m.geom(u).name} / {names.get(other, m.geom(v).name)}"
                        )
                    if moving and phase in ("lift", "carry", "place"):
                        pair = {m.body(m.geom_bodyid[h]).name for h in (u, v)}
                        if moving in pair and len(pair) > 1:
                            obstacle = next(iter(pair - {moving}))
                            if obstacle == "board" and data.contact.dist[ci] >= -0.0001:
                                continue
                            if (
                                obstacle == "world"
                                and "working_surface"
                                in (m.geom(u).name, m.geom(v).name)
                                and data.contact.dist[ci] >= -0.0001
                            ):
                                continue
                            raise ValueError(
                                f"Контакт переносимой фигуры с {names.get(obstacle,obstacle)}"
                            )
    return counter
