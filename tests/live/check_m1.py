"""M1 acceptance check, run with system ROS 2 Python while the sim is playing:

    source /opt/ros/lyrical/setup.bash && source install/setup.bash
    python3 tests/live/check_m1.py [--drive r1] [--lift r2]

Checks: /warehouse/grid arrives (transient local) and matches out/grid.json; every robot publishes world-frame odom
at its home pose (axle 0.318 m ahead of the home cell centre, heading +x); /clock runs; ``cmd_vel`` drives a robot
forward by the expected distance; ``lift_cmd`` raises a lift (joint_states feedback). Prints a JSON report and exits
non-zero if a check fails.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import rclpy
from amr_swarm_interfaces.msg import GridInfo
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState

ROOT = Path(__file__).resolve().parents[2]


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", default="r1")
    ap.add_argument("--lift", default="r2")
    ap.add_argument("--timeout", type=float, default=60.0)
    a = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node("check_m1")
    report: dict = {"checks": {}}
    ok_all = True

    def check(name: str, ok: bool, **detail) -> None:
        nonlocal ok_all
        ok_all &= bool(ok)
        report["checks"][name] = {"ok": bool(ok), **detail}

    grid: list[GridInfo] = []
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(GridInfo, "/warehouse/grid", grid.append, latched)
    clock: list[float] = []
    node.create_subscription(Clock, "/clock", lambda m: clock.append(m.clock.sec + m.clock.nanosec * 1e-9), 10)

    t0 = time.time()
    while not grid and time.time() - t0 < a.timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
    check("grid_received", bool(grid), wait_s=round(time.time() - t0, 2))
    if not grid:
        print(json.dumps(report, indent=1))
        return 1
    g = grid[0]
    saved = json.loads((ROOT / "out" / "grid.json").read_text())
    check("grid_matches_file", list(g.accessible) == saved["accessible"] and list(g.turn_mask) == saved["turn_mask"]
          and g.cols == saved["cols"] and g.rows == saved["rows"],
          cols=g.cols, rows=g.rows, robots=list(g.robot_names))

    odom: dict[str, list[Odometry]] = {n: [] for n in g.robot_names}
    joints: dict[str, list[JointState]] = {n: [] for n in g.robot_names}
    for n in g.robot_names:
        node.create_subscription(Odometry, f"/{n}/odom", odom[n].append, 10)
        node.create_subscription(JointState, f"/{n}/joint_states", joints[n].append, 10)
    t0 = time.time()
    while time.time() - t0 < a.timeout and not all(odom[n] and joints[n] for n in g.robot_names):
        rclpy.spin_once(node, timeout_sec=0.05)

    def centre(i: int) -> tuple[float, float]:
        c, r = i % g.cols, i // g.cols
        return g.origin_x + (c + 0.5) * g.cell_size, g.origin_y + (r + 0.5) * g.cell_size

    poses = {}
    for k, n in enumerate(g.robot_names):
        if not odom[n]:
            check(f"odom_{n}", False, error="no odom")
            continue
        m = odom[n][-1]
        cx, cy = centre(g.home_cells[k])
        ex, ey = cx - g.robot_centre_offset, cy  # heading +x: axle ahead of the cell centre
        p = m.pose.pose.position
        err = math.hypot(p.x - ex, p.y - ey)
        yaw = math.degrees(yaw_of(m.pose.pose.orientation))
        poses[n] = (p.x, p.y)
        check(f"odom_{n}", err < 0.05 and abs(yaw) < 2.0 and m.header.frame_id == "world",
              pos=[round(p.x, 3), round(p.y, 3)], expected=[round(ex, 3), round(ey, 3)], err=round(err, 4),
              yaw_deg=round(yaw, 2), frame=m.header.frame_id, child=m.child_frame_id)
    t0 = time.time()  # with many robots the odom stream dominates the callbacks: wait for the clock to advance
    while time.time() - t0 < 15.0 and not (len(clock) > 2 and clock[-1] - clock[0] > 0.5):
        rclpy.spin_once(node, timeout_sec=0.02)
    check("clock_running", len(clock) > 2 and clock[-1] - clock[0] > 0.5,
          sim_time=round(clock[-1], 2) if clock else None, advanced=round(clock[-1] - clock[0], 2) if clock else None)
    # counted after clock messages arrived: discovery of the publishing node (Isaac's bridge) may lag the grid
    check("single_simulator", node.count_publishers("/clock") == 1, clock_publishers=node.count_publishers("/clock"))

    def spin_for(sim_seconds: float) -> None:
        start = clock[-1]
        while clock[-1] - start < sim_seconds:
            rclpy.spin_once(node, timeout_sec=0.02)

    # ---- drive: 0.5 m/s for 2 s of sim time -> ~1.0 m along +x
    if a.drive in odom and odom[a.drive]:
        pub = node.create_publisher(Twist, f"/{a.drive}/cmd_vel", 10)
        p0 = odom[a.drive][-1].pose.pose.position
        tw = Twist()
        tw.linear.x = 0.5
        start = clock[-1]
        n0 = len(odom[a.drive])
        while clock[-1] - start < 2.0:
            pub.publish(tw)
            rclpy.spin_once(node, timeout_sec=0.02)
        vmax = max((m.twist.twist.linear.x for m in odom[a.drive][n0:]), default=0.0)
        wheels = joints[a.drive][-1] if joints[a.drive] else None
        wv = None
        if wheels is not None and "left_wheel_joint" in wheels.name and wheels.velocity:
            wv = round(wheels.velocity[list(wheels.name).index("left_wheel_joint")], 3)
        pub.publish(Twist())
        spin_for(1.5)
        p1 = odom[a.drive][-1].pose.pose.position
        dx, dy = p1.x - p0.x, p1.y - p0.y
        check(f"drive_{a.drive}", 0.85 < dx < 1.25 and abs(dy) < 0.05, dx=round(dx, 3), dy=round(dy, 3),
              odom_vmax=round(vmax, 3), left_wheel_vel=wv,
              subscribers_on_cmd_vel=node.count_subscribers(f"/{a.drive}/cmd_vel"))

    # ---- lift: raise to 0.04 m, read lift_joint from joint_states
    if a.lift in joints and joints[a.lift]:
        pub = node.create_publisher(JointState, f"/{a.lift}/lift_cmd", 10)
        cmd = JointState()
        cmd.name, cmd.position = ["lift_joint"], [0.04]
        start = clock[-1]
        while clock[-1] - start < 1.0:
            pub.publish(cmd)
            rclpy.spin_once(node, timeout_sec=0.02)
        js = joints[a.lift][-1]
        q = js.position[list(js.name).index("lift_joint")] if "lift_joint" in js.name else None
        check(f"lift_{a.lift}", q is not None and abs(q - 0.04) < 0.003, lift_q=None if q is None else round(q, 4))
        cmd.position = [0.0]
        for _ in range(20):
            pub.publish(cmd)
            rclpy.spin_once(node, timeout_sec=0.02)

    report["ok"] = ok_all
    print(json.dumps(report, indent=1))
    node.destroy_node()
    rclpy.shutdown()
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
