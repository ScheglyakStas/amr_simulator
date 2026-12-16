"""Physics phase of the M0 probe (imported by probe_assets.py inside a running SimulationApp).

Measures, for one iw_hub asset on a flat ground plane:
* settle height of the robot origin (wheel axle) and the lift link top with the lift down and fully up, lift travel time;
* differential drive response (commanded vs. measured linear / angular speed) and the centre of rotation of a spin;
* whether IsaacComputeOdometry's position output is world-frame or relative to the start pose.
"""

from __future__ import annotations

import math

import numpy as np

DT = 1.0 / 60.0
ROBOT_PATH = "/World/iw_hub"
START_XY = (2.0, 1.0)
START_YAW = math.pi / 2
WHEEL_RADIUS = 0.0811
WHEEL_BASE = 0.579


def _yaw(q_wxyz) -> float:
    w, x, y, z = q_wxyz
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def phase_physics(app, assets: str, robot_asset: str) -> dict:
    import isaacsim.core.experimental.utils.app as app_utils
    import omni.graph.core as og
    import omni.usd
    import usdrt.Sdf
    from isaacsim.core.experimental.objects import GroundPlane
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.experimental.utils.app import enable_extension
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import Gf, UsdGeom


    enable_extension("isaacsim.robot.wheeled_robots")
    ctx = omni.usd.get_context()
    ctx.new_stage()
    app.update()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    SimulationManager.setup_simulation(dt=DT, device="cpu")
    GroundPlane("/World/ground", sizes=50.0)

    prim = stage.DefinePrim(ROBOT_PATH, "Xform")
    prim.GetReferences().AddReference(assets + robot_asset)
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(START_XY[0], START_XY[1], 0.0811 + 0.005))
    xf.AddRotateZOp().Set(math.degrees(START_YAW))
    for _ in range(5):
        app.update()

    keys = og.Controller.Keys
    _, nodes, _, _ = og.Controller.edit(
        {"graph_path": "/World/DriveGraph", "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("tick", "omni.graph.action.OnPlaybackTick"),
                ("diff", "isaacsim.robot.wheeled_robots.DifferentialController"),
                ("art", "isaacsim.core.nodes.IsaacArticulationController"),
                ("odom", "isaacsim.core.nodes.IsaacComputeOdometry"),
            ],
            keys.CONNECT: [
                ("tick.outputs:tick", "diff.inputs:execIn"),
                ("tick.outputs:tick", "art.inputs:execIn"),
                ("tick.outputs:tick", "odom.inputs:execIn"),
                ("diff.outputs:velocityCommand", "art.inputs:velocityCommand"),
            ],
            keys.SET_VALUES: [
                ("art.inputs:jointNames", ["left_wheel_joint", "right_wheel_joint"]),
                ("art.inputs:robotPath", ROBOT_PATH),
                ("diff.inputs:wheelRadius", WHEEL_RADIUS),
                ("diff.inputs:wheelDistance", WHEEL_BASE),
                ("odom.inputs:chassisPrim", [usdrt.Sdf.Path(ROBOT_PATH)]),
            ],
        },
    )
    odom = nodes[3]

    def cmd(v: float, w: float) -> None:
        og.Controller.attribute("/World/DriveGraph/diff.inputs:linearVelocity").set(v)
        og.Controller.attribute("/World/DriveGraph/diff.inputs:angularVelocity").set(w)

    def odom_out(name: str):
        return np.array(og.DataView.get(og.Controller.attribute(f"outputs:{name}", odom)), dtype=float)

    app_utils.play(commit=True)
    app.update()
    robot = Articulation(ROBOT_PATH)
    lift_link = RigidPrim(f"{ROBOT_PATH}/lift")
    lift_idx = robot.get_dof_indices(["lift_joint"])

    def step(n: int = 1) -> None:
        for _ in range(n):
            app.update()

    def pose():
        p, q = robot.get_world_poses()
        p, q = p.numpy()[0], q.numpy()[0]
        return p, _yaw(q)

    def lift_z() -> float:
        p, _ = lift_link.get_world_poses()
        return float(p.numpy()[0][2])

    def lift_q() -> float:
        return float(robot.get_dof_positions().numpy()[0][int(lift_idx.numpy()[0])])

    out: dict = {"asset": robot_asset, "dt": DT, "dof_names": robot.dof_names,
                 "link_names": robot.link_names}

    # ---- settle
    cmd(0.0, 0.0)
    step(120)
    p0, yaw0 = pose()
    out["settle"] = {"origin_z": round(float(p0[2]), 4), "yaw_deg": round(math.degrees(yaw0), 2),
                     "lift_link_origin_z": round(lift_z(), 4), "lift_q": round(lift_q(), 4)}
    # lift link top above its origin, from the USD inspection: lift bbox max z (0.1501) is relative to the robot
    # origin at rest, so top-above-floor = origin_z + 0.1501 + lift travel
    lift_top_rel = 0.1501

    # ---- lift up / down (position target on lift_joint)
    res = {}
    for target in (0.04, 0.0):
        robot.set_dof_position_targets(positions=np.array([[target]]), dof_indices=lift_idx)
        t = 0
        while t < 600:
            step()
            t += 1
            if abs(lift_q() - target) < 0.001:
                break
        step(30)
        p, _ = pose()
        res["up" if target > 0 else "down"] = {
            "target": target, "q": round(lift_q(), 4), "time_s": round(t * DT, 3),
            "lift_link_origin_z": round(lift_z(), 4),
            "lift_top_above_floor": round(float(p[2]) + lift_top_rel + lift_q(), 4),
        }
    out["lift"] = res

    # ---- odometry frame: position output after settling vs. world pose
    po = odom_out("position")
    out["odometry"] = {"position_output": [round(v, 4) for v in po], "world_pose": [round(float(v), 4) for v in p0],
                       "frame": "world" if np.linalg.norm(po[:2] - p0[:2]) < 0.05 else "start-relative"}

    # ---- straight drive
    drive = []
    for v in (0.5, 1.0, 1.5, 2.0):
        pa, ya = pose()
        cmd(v, 0.0)
        step(int(1.5 / DT))
        lin = float(odom_out("linearVelocity")[0])
        pb, yb = pose()
        cmd(0.0, 0.0)
        step(int(1.5 / DT))
        pc, _ = pose()
        drive.append({"cmd": v, "measured": round(lin, 3), "heading_drift_deg": round(math.degrees(yb - ya), 2),
                      "stop_distance": round(float(np.linalg.norm(pc[:2] - pb[:2])), 3)})
    out["drive"] = drive

    # ---- spin: measured rate and centre of rotation (track the origin while spinning 180 deg)
    spin = []
    for w in (0.8, 1.5):
        pa, ya = pose()
        cmd(0.0, w)
        path = []
        for _ in range(int(math.pi / w / DT)):
            step()
            path.append(pose()[0][:2].copy())
        ang = float(odom_out("angularVelocity")[2])
        cmd(0.0, 0.0)
        step(60)
        pb, yb = pose()
        path = np.array(path)
        spin.append({"cmd": w, "measured": round(ang, 3),
                     "origin_wander_max": round(float(np.max(np.linalg.norm(path - pa[:2], axis=1))), 4),
                     "yaw_change_deg": round(math.degrees((yb - ya + math.pi) % (2 * math.pi) - math.pi), 1)})
    out["spin"] = spin
    app_utils.stop(commit=True)
    return out
