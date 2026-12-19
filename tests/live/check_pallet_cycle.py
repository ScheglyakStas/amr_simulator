"""Scene-service acceptance check, runnable against mock_sim (M2) and Isaac Sim (M3):

    source /opt/ros/lyrical/setup.bash && source install/setup.bash
    python3 tests/live/check_pallet_cycle.py [--robot r0]

Drives one robot along its own grid row (home on the -x wall -> offload on the +x wall, both in the same row) with a
small odometry-feedback controller and runs two full pallet cycles through /scene/spawn_order, /scene/pickup and
/scene/release, including the preconditions the services must reject. If /mock/contacts exists (mock sim), any
contact fails the check. Prints a JSON report; exit code 0 if everything passed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import rclpy
from amr_swarm_interfaces.msg import GridInfo
from amr_swarm_interfaces.srv import Pickup, Release, SpawnOrder
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import String


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Rig:
    def __init__(self, node, robot: str, grid: GridInfo):
        self.node, self.robot, self.g = node, robot, grid
        self.k = list(grid.robot_names).index(robot)
        self.odom: Odometry | None = None
        self.lift_q = 0.0
        self.t = 0.0
        self.contacts: list[dict] = []
        self.fresh = False
        # depth 1: a controller must act on the newest pose; a deeper queue feeds it stale poses whenever the
        # callbacks fall behind the publishers (odom, joints and clock each arrive at the sim rate)
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(Odometry, f"/{robot}/odom", self._odom, latest)
        node.create_subscription(JointState, f"/{robot}/joint_states", self._joints, latest)
        node.create_subscription(Clock, "/clock", lambda m: setattr(self, "t", m.clock.sec + m.clock.nanosec * 1e-9),
                                 latest)
        node.create_subscription(String, "/mock/contacts", lambda m: self.contacts.append(json.loads(m.data)), 100)
        self.cmd = node.create_publisher(Twist, f"/{robot}/cmd_vel", 10)
        self.lift = node.create_publisher(JointState, f"/{robot}/lift_cmd", 10)
        self.cli = {"spawn": node.create_client(SpawnOrder, "/scene/spawn_order"),
                    "pickup": node.create_client(Pickup, "/scene/pickup"),
                    "release": node.create_client(Release, "/scene/release")}

    def _odom(self, m):
        self.odom = m
        self.fresh = True

    def _joints(self, m):
        if "lift_joint" in m.name:
            self.lift_q = m.position[list(m.name).index("lift_joint")]

    def spin(self, sec: float = 0.02):
        rclpy.spin_once(self.node, timeout_sec=sec)

    def wait_sim(self, seconds: float):
        t0 = self.t
        while self.t - t0 < seconds:
            self.spin()

    def centre(self, cell: int):
        g = self.g
        c, r = cell % g.cols, cell // g.cols
        return g.origin_x + (c + 0.5) * g.cell_size, g.origin_y + (r + 0.5) * g.cell_size

    def pose(self):
        p, q = self.odom.pose.pose.position, self.odom.pose.pose.orientation
        return p.x, p.y, yaw_of(q)

    def drive_to_cell(self, cell: int, v_max: float = 1.0, timeout: float = 60.0) -> float:
        """Heading stays E (yaw 0): drive forward / backward along the row until the geometric centre is on the
        cell centre. Returns the final centre error [m]."""
        cx, cy = self.centre(cell)
        tx = cx - self.g.robot_centre_offset  # axle target (heading E)
        t0, settled = self.t, 0
        while self.t - t0 < timeout:
            self.spin(0.005)
            if not self.fresh:
                continue
            self.fresh = False
            x, y, yaw = self.pose()
            ex = tx - x
            v = max(-v_max, min(v_max, 1.5 * ex))
            if abs(v) < 0.05 and abs(ex) > 0.005:
                v = math.copysign(0.05, ex)
            th_des = -math.copysign(1.0, v) * max(-0.3, min(0.3, 1.5 * (y - cy))) if abs(v) > 1e-3 else 0.0
            w = 3.0 * (th_des - yaw)
            tw = Twist()
            tw.linear.x, tw.angular.z = v, w
            self.cmd.publish(tw)
            settled = settled + 1 if abs(ex) < 0.01 and abs(self.odom.twist.twist.linear.x) < 0.02 else 0
            if settled > 10:
                break
        self.cmd.publish(Twist())
        self.wait_sim(0.5)
        x, y, yaw = self.pose()
        gx = x + self.g.robot_centre_offset * math.cos(yaw)
        gy = y + self.g.robot_centre_offset * math.sin(yaw)
        return math.hypot(gx - cx, gy - cy)

    def set_lift(self, q: float):
        m = JointState()
        m.name, m.position = ["lift_joint"], [q]
        t0 = self.t
        while self.t - t0 < 1.5:
            self.lift.publish(m)
            self.spin()

    def call(self, what: str, **kw):
        cli = self.cli[what]
        if not cli.wait_for_service(timeout_sec=10.0):
            return False, f"service {what} not available"
        req = cli.srv_type.Request()
        for k, v in kw.items():
            setattr(req, k, v)
        fut = cli.call_async(req)
        while not fut.done():
            self.spin()
        r = fut.result()
        return bool(r.ok), r.message


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="r0")
    a = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node("check_pallet_cycle")
    grids: list[GridInfo] = []
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(GridInfo, "/warehouse/grid", grids.append, qos)
    t0 = time.time()
    while not grids and time.time() - t0 < 30:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not grids:
        print(json.dumps({"ok": False, "error": "no /warehouse/grid"}))
        return 1
    rig = Rig(node, a.robot, grids[0])
    while rig.odom is None or rig.t == 0.0:
        rig.spin()
    n_clock = node.count_publishers("/clock")  # after clock messages arrived (discovery may lag the grid)
    if n_clock != 1:
        print(json.dumps({"ok": False, "error": f"{n_clock} /clock publishers: exactly one simulator must run"}))
        return 1
    g = grids[0]
    home, offload = g.home_cells[rig.k], g.offload_cells[rig.k]
    row, c_home, c_off = home // g.cols, home % g.cols, offload % g.cols
    assert row == offload // g.cols, "home and offload must share a row for this check"
    cell = lambda c: row * g.cols + c  # noqa: E731
    steps, ok_all = [], True

    def record(name, ok, **kw):
        nonlocal ok_all
        ok_all &= bool(ok)
        steps.append({"step": name, "ok": bool(ok), **kw})

    tag = f"chk{int(time.time()) % 100000}"
    for k, c_pick in enumerate((c_home + 3, (c_home + c_off) // 2)):
        oid = f"{tag}_{k}"
        ok, msg = rig.call("spawn", order_id=oid, cell=cell(c_pick))
        record(f"spawn {oid}@col{c_pick}", ok, msg=msg)
        ok, msg = rig.call("spawn", order_id=oid + "_dup", cell=cell(c_pick))
        record("reject spawn on an occupied stand", not ok, msg=msg)
        err = rig.drive_to_cell(cell(c_pick))
        record(f"centred under {oid}", err < 0.05, err=round(err, 4))
        ok, msg = rig.call("pickup", robot=a.robot, order_id=oid)
        record("reject pickup with the lift down", not ok, msg=msg)
        rig.set_lift(0.04)
        record("lift raised", rig.lift_q > 0.035, lift=round(rig.lift_q, 4))
        ok, msg = rig.call("pickup", robot=a.robot, order_id=oid)
        expect_removed = k > 0
        record(f"pickup {oid}", ok and (("removed delivered pallet" in msg) == expect_removed), msg=msg)
        ok, msg = rig.call("release", robot=a.robot)
        record("reject release away from the offload stand", not ok, msg=msg)
        err = rig.drive_to_cell(offload, v_max=1.2)
        record("centred on the offload stand", err < 0.05, err=round(err, 4))
        ok, msg = rig.call("release", robot=a.robot)
        record(f"release {oid}", ok, msg=msg)
        rig.set_lift(0.0)
        err = rig.drive_to_cell(cell(c_off - 1))
        record("backed out of the offload stand", err < 0.05, err=round(err, 4))
    record("no contacts (mock sim only)", not rig.contacts, contacts=rig.contacts[:5])
    print(json.dumps({"ok": ok_all, "robot": a.robot, "sim_time": round(rig.t, 2), "steps": steps}, indent=1))
    node.destroy_node()
    rclpy.shutdown()
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
