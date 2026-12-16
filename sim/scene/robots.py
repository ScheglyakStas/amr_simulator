"""iw.hub robots and their ROS 2 bridge graphs.

Per robot ``rN`` (prim ``/World/Robots/rN``, graph ``/World/Graphs/rN``), all play-gated by OnPlaybackTick:

* ``/rN/cmd_vel`` (geometry_msgs/Twist) -> DifferentialController -> wheel velocity targets,
* ``/rN/lift_cmd`` (sensor_msgs/JointState, name ``lift_joint``, position in m) -> lift position target,
* ``/rN/odom`` (nav_msgs/Odometry): **world-frame** ground-truth pose of the robot origin (drive axle), frame
  ``world`` -> ``rN/base_link``; velocities in the robot frame,
* ``/rN/joint_states`` (sensor_msgs/JointState): all joints, used for lift feedback.

One shared graph publishes ``/clock``.

World pose (M1 finding): IsaacReadWorldPose returns the *authored* USD pose (physics writes to Fabric, not USD), so
it stays at the spawn pose. IsaacComputeOdometry tracks the physics pose but relative to the start pose (M0). Robots
therefore spawn with yaw 0, where the start frame is world-aligned, and the graph adds the spawn translation to the
odometry position (ConstantDouble3 + Add). The orientation is the odometry orientation (start yaw 0 = world yaw).
"""

from __future__ import annotations

import math

ROBOTS_ROOT = "/World/Robots"
GRAPHS_ROOT = "/World/Graphs"
WHEEL_JOINTS = ["left_wheel_joint", "right_wheel_joint"]
LIFT_JOINT = "lift_joint"
SPAWN_Z = 0.081  # wheel radius: the robot origin (axle) height when standing on the floor


def spawn_robot(stage, name: str, asset_url: str, x: float, y: float, yaw: float, z: float = SPAWN_Z) -> str:
    """Reference the iw_hub asset at ``/World/Robots/<name>`` with its origin (drive axle) at (x, y), heading yaw."""
    from pxr import Gf, UsdGeom

    path = f"{ROBOTS_ROOT}/{name}"
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(asset_url)
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
    xf.AddRotateZOp().Set(math.degrees(yaw))
    return path


def create_clock_graph(path: str = f"{GRAPHS_ROOT}/clock") -> None:
    import omni.graph.core as og

    keys = og.Controller.Keys
    og.Controller.edit(
        {"graph_path": path, "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("tick", "omni.graph.action.OnPlaybackTick"),
                ("time", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("clock", "isaacsim.ros2.bridge.ROS2PublishClock"),
            ],
            keys.SET_VALUES: [("clock.inputs:topicName", "/clock")],
            keys.CONNECT: [
                ("tick.outputs:tick", "clock.inputs:execIn"),
                ("time.outputs:simulationTime", "clock.inputs:timeStamp"),
            ],
        },
    )


def create_robot_graph(name: str, robot_path: str, wheel_radius: float, wheel_base: float,
                       spawn_xyz: tuple[float, float, float], spawn_yaw: float) -> str:
    """``spawn_xyz`` / ``spawn_yaw``: the pose the robot was spawned at (yaw must be 0, see the module docstring)."""
    if abs(spawn_yaw) > 1e-9:
        raise NotImplementedError("world-frame odometry needs robots spawned with yaw 0")
    import omni.graph.core as og
    import usdrt.Sdf

    keys = og.Controller.Keys
    path = f"{GRAPHS_ROOT}/{name}"
    og.Controller.edit(
        {"graph_path": path, "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("tick", "omni.graph.action.OnPlaybackTick"),
                ("time", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                # drive
                ("twist", "isaacsim.ros2.bridge.ROS2SubscribeTwist"),
                ("lin", "omni.graph.nodes.BreakVector3"),
                ("ang", "omni.graph.nodes.BreakVector3"),
                ("diff", "isaacsim.robot.wheeled_robots.DifferentialController"),
                ("wheels", "isaacsim.core.nodes.IsaacArticulationController"),
                # lift
                ("liftSub", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
                ("lift", "isaacsim.core.nodes.IsaacArticulationController"),
                # ground-truth odometry
                ("vel", "isaacsim.core.nodes.IsaacComputeOdometry"),
                ("spawn", "omni.graph.nodes.ConstantDouble3"),
                ("worldPos", "omni.graph.nodes.Add"),
                ("odom", "isaacsim.ros2.bridge.ROS2PublishOdometry"),
                ("readJoints", "isaacsim.sensors.physics.IsaacReadJointState"),
                ("joints", "isaacsim.ros2.bridge.ROS2PublishJointState"),
            ],
            keys.SET_VALUES: [
                ("twist.inputs:topicName", f"/{name}/cmd_vel"),
                ("diff.inputs:wheelRadius", wheel_radius),
                ("diff.inputs:wheelDistance", wheel_base),
                ("wheels.inputs:robotPath", robot_path),
                ("wheels.inputs:jointNames", WHEEL_JOINTS),
                ("liftSub.inputs:topicName", f"/{name}/lift_cmd"),
                ("lift.inputs:robotPath", robot_path),
                ("spawn.inputs:value", [float(v) for v in spawn_xyz]),
                ("vel.inputs:chassisPrim", [usdrt.Sdf.Path(robot_path)]),
                ("odom.inputs:topicName", f"/{name}/odom"),
                ("odom.inputs:odomFrameId", "world"),
                ("odom.inputs:chassisFrameId", f"{name}/base_link"),
                ("odom.inputs:publishRawVelocities", False),  # project the world velocities into the robot frame
                ("joints.inputs:topicName", f"/{name}/joint_states"),
                ("readJoints.inputs:prim", [usdrt.Sdf.Path(robot_path)]),
            ],
            keys.CONNECT: [
                ("tick.outputs:tick", "twist.inputs:execIn"),
                ("tick.outputs:tick", "wheels.inputs:execIn"),
                ("twist.outputs:execOut", "diff.inputs:execIn"),
                ("twist.outputs:linearVelocity", "lin.inputs:tuple"),
                ("twist.outputs:angularVelocity", "ang.inputs:tuple"),
                ("lin.outputs:x", "diff.inputs:linearVelocity"),
                ("ang.outputs:z", "diff.inputs:angularVelocity"),
                ("diff.outputs:velocityCommand", "wheels.inputs:velocityCommand"),
                ("tick.outputs:tick", "liftSub.inputs:execIn"),
                ("liftSub.outputs:execOut", "lift.inputs:execIn"),
                ("liftSub.outputs:jointNames", "lift.inputs:jointNames"),
                ("liftSub.outputs:positionCommand", "lift.inputs:positionCommand"),
                ("tick.outputs:tick", "vel.inputs:execIn"),
                ("vel.outputs:execOut", "odom.inputs:execIn"),
                ("time.outputs:simulationTime", "odom.inputs:timeStamp"),
                ("vel.outputs:position", "worldPos.inputs:a"),
                ("spawn.inputs:value", "worldPos.inputs:b"),
                ("worldPos.outputs:sum", "odom.inputs:position"),
                ("vel.outputs:orientation", "odom.inputs:orientation"),
                ("vel.outputs:globalLinearVelocity", "odom.inputs:linearVelocity"),
                ("vel.outputs:angularVelocity", "odom.inputs:angularVelocity"),
                ("tick.outputs:tick", "readJoints.inputs:execIn"),
                ("readJoints.outputs:execOut", "joints.inputs:execIn"),
                ("readJoints.outputs:jointNames", "joints.inputs:jointNames"),
                ("readJoints.outputs:jointPositions", "joints.inputs:jointPositions"),
                ("readJoints.outputs:jointVelocities", "joints.inputs:jointVelocities"),
                ("readJoints.outputs:jointEfforts", "joints.inputs:jointEfforts"),
                ("readJoints.outputs:jointDofTypes", "joints.inputs:jointDofTypes"),
                ("readJoints.outputs:stageMetersPerUnit", "joints.inputs:stageMetersPerUnit"),
                ("readJoints.outputs:sensorTime", "joints.inputs:sensorTime"),
                ("time.outputs:simulationTime", "joints.inputs:timeStamp"),
            ],
        },
    )
    return path

