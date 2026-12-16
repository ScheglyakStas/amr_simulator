"""The ROS side of the demo: (optionally) the mock sim, the warehouse manager and one robot_agent per robot.

    ros2 launch amr_swarm demo.launch.py robots:=4 algo:=cbs mock:=true rate:=4.0   (algo: cbs | tpts | cbba | solo)

With mock:=false the Isaac Sim process (sim/run_sim.py) must already be running and publishing /warehouse/grid;
``robots`` must match the number of robots it spawned.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = {
    "robots": ("4", "number of robots"),
    "algo": ("cbs", "coordination algorithm: cbs (centralized), tpts, cbba (distributed), solo (test)"),
    "mock": ("false", "start the kinematic mock sim instead of using Isaac Sim"),
    "rate": ("1.0", "mock sim real-time factor (0 = as fast as possible)"),
    "step_time": ("3.0", "duration of one grid step [s]"),
    "order_interval": ("20.0", "mean time between orders [s of sim time]"),
    "max_open": ("0", "cap on waiting orders (0 = number of robots)"),
    "seed": ("1", "order generator seed"),
    "home_clearance": ("4", "no orders within this many cells (Chebyshev) of any robot's start cell"),
    "duration": ("0.0", "stop spawning orders after this long [s of sim time] (0 = never)"),
    "run_name": ("", "output folder name under out/runs (default: time stamp + algo)"),
    "cbs_w": ("1.2", "CBS suboptimality bound (focal search; 1.0 = optimal CBS)"),
    "cbs_budget": ("1.0", "CBS wall-clock budget per round [s], then prioritized planning"),
    "cbba_bundle": ("2", "CBBA bundle size"),
    "comm_range": ("0.0", "CBBA communication range [m] (0 = unlimited)"),
    "gui": ("true", "open the fleet monitor window (2D map, robot list, Deactivate / Kill)"),
    "monitor_shots": ("", "fleet monitor: save window captures to this folder (checks)"),
}


def _nodes(context):
    v = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
    n = int(v["robots"])
    sim_time = {"use_sim_time": True}
    out = []
    if v["mock"].lower() in ("1", "true", "yes"):
        out.append(Node(package="amr_swarm", executable="mock_sim", name="mock_sim", output="screen",
                        parameters=[{"robots": n, "rate": float(v["rate"])}]))
    out.append(Node(package="amr_swarm", executable="warehouse_manager", name="warehouse_manager", output="screen",
                    parameters=[sim_time, {"step_time": float(v["step_time"]),
                                           "order_interval": float(v["order_interval"]),
                                           "max_open": int(v["max_open"]), "seed": int(v["seed"]),
                                           "duration": float(v["duration"]), "algo": v["algo"],
                                           "home_clearance": int(v["home_clearance"]),
                                           "run_name": v["run_name"]}]))
    if v["gui"].lower() in ("1", "true", "yes"):
        out.append(Node(package="amr_swarm", executable="fleet_monitor", name="fleet_monitor", output="screen",
                        parameters=[sim_time, {"screenshot_dir": v["monitor_shots"]}]))
    if v["algo"] == "cbs":
        out.append(Node(package="amr_swarm", executable="fleet_planner", name="fleet_planner", output="screen",
                        parameters=[sim_time, {"cbs_w": float(v["cbs_w"]), "cbs_budget": float(v["cbs_budget"])}]))
    for i in range(n):
        out.append(Node(package="amr_swarm", executable="robot_agent", name=f"agent_r{i}", output="screen",
                        parameters=[sim_time, {"name": f"r{i}", "algo": v["algo"],
                                               "step_time": float(v["step_time"]),
                                               "cbba_bundle": int(v["cbba_bundle"]),
                                               "comm_range": float(v["comm_range"])}]))
    return out


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=d, description=h) for k, (d, h) in ARGS.items()]
                             + [OpaqueFunction(function=_nodes)])
