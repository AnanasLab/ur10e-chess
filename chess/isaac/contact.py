"""Bistable LEAP paddle on a PhysX revolute joint. The fingers must push it across neutral."""
import numpy as np
from pxr import UsdPhysics as P, UsdGeom, PhysxSchema as X, Gf
from .model import mat, shapes, shape_pose, R
from .physx import write_pose


def clock_joint(px):
    s = px.items["clock"]
    paddle = list(shapes(s))[16:]
    assert len(paddle) == 8
    px.rest = shape_pose(paddle[0])
    px.axis = s["pose"] @ mat(px.rest[:3, 3])
    start = s["pose"] @ px.rest
    node = UsdGeom.Xform.Define(px.stage, "/World/Props/paddle")
    body = node.GetPrim()
    write_pose(body, start)
    P.RigidBodyAPI.Apply(body)
    P.MassAPI.Apply(body).CreateMassAttr(.012)
    X.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.)
    X.PhysxRigidBodyAPI.Apply(body).CreateSleepThresholdAttr(0.)
    for i, g in enumerate(paddle):
        px.geom(f"/World/Props/paddle/p{i}", dict(g, p=[0.,0.,0.], q=[0.,0.,0.,1.]))
    joint = P.RevoluteJoint.Define(px.stage, "/World/Lever")
    joint.CreateBody1Rel().SetTargets([body.GetPath()])
    joint.CreateAxisAttr("Y")
    joint.CreateLocalPos0Attr(Gf.Vec3f(*px.axis[:3, 3].tolist()))
    q = R.from_matrix(px.axis[:3,:3]).as_quat()
    joint.CreateLocalRot0Attr(Gf.Quatf(float(q[3]), *q[:3].tolist()))
    joint.CreateLowerLimitAttr(-4.3)
    joint.CreateUpperLimitAttr(4.3)
    px.drive = P.DriveAPI.Apply(joint.GetPrim(), "angular")
    px.drive.CreateTypeAttr("force")
    px.drive.CreateStiffnessAttr(.0005)
    px.drive.CreateDampingAttr(.000018)
    px.drive.CreateMaxForceAttr(.003)
    px.sign = 1 if px.rest[0,2] > 0 else -1
    px.drive.CreateTargetPositionAttr(10.*px.sign)
    px.paddle = node


def rocker_state(px, states):
    transform = np.asarray(px.paddle.GetLocalTransformation()).T.copy()
    relative = np.linalg.solve(px.axis, transform)
    angle = float(np.arctan2(relative[0,2], relative[0,0]))
    # A passive detent reverses only after physical rotation through zero.
    if angle * px.sign < -.001:
        px.sign *= -1
        px.drive.GetTargetPositionAttr().Set(10.*px.sign)
    states["rocker_mesh"] = dict(pose=transform @ np.linalg.inv(px.rest), tilt=angle)
