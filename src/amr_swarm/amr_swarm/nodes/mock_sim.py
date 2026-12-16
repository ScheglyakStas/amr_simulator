"""mock_sim: the Isaac Sim ROS interface on top of the kinematic MockWorld, for running the stack without Isaac.

    ros2 run amr_swarm mock_sim --ros-args -p robots:=4 -p rate:=1.0

Same topics and services as sim/run_sim.py:
  publishes  /clock, /warehouse/grid (GridInfo, transient local), /rN/odom (world frame, axle pose),
             /rN/joint_states (left_wheel_joint, right_wheel_joint, lift_joint)
  subscribes /rN/cmd_vel (Twist), /rN/lift_cmd (JointState, lift_joint position)
  services   /scene/spawn_order, /scene/pickup, /scene/release
Extra (mock only): /mock/scene (std_msgs/String, JSON, 2 Hz) and /mock/contacts (std_msgs/String, JSON per new
contact). At shutdown the contact summary is written to out/mock_contacts.json.

Parameters: robots (4), rate (real-time factor; 0 = as fast as possible), dt (0.02 s), grid_file / fine_map_file
(default out/grid.json, out/fine_map.npz), check_collisions (true, at 10 Hz of sim time), vel_tau (0.08 s).
"""

from __future__ import annotations

import json
import signal
import math
import threading
import time
from pathlib import Path

import rclpy
from amr_swarm_interfaces.srv import Pickup, Release, SpawnOrder
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from amr_swarm_interfaces.msg import GridInfo

from ..config import load_demo, load_measured, robot_geometry, workspace
from ..core.grid import FineMap, Grid
from ..mock.world import MockWorld
from ..ros_conv import grid_to_msg, latched_qos


def stamp(t: float):
    from builtin_interfaces.msg import Time

    ns = int(round(t * 1e9))
    return Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


class MockSim(Node):
    def __init__(self):
        super().__init__("mock_sim")
        ws = workspace()
        cfg, measured = load_demo(ws), load_measured(ws)
        n = int(self.declare_parameter("robots", int(cfg["robots"]["count"])).value)
        self.rate = float(self.declare_parameter("rate", 1.0).value)
        self.dt = float(self.declare_parameter("dt", 0.02).value)
        grid_file = self.declare_parameter("grid_file", str(ws / "out" / "grid.json")).value
        fine_file = self.declare_parameter("fine_map_file", str(ws / "out" / "fine_map.npz")).value
        self.check = bool(self.declare_parameter("check_collisions", True).value)
        vel_tau = float(self.declare_parameter("vel_tau", 0.08).value)
        self.out = ws / "out"
        self.lock = threading.Lock()  # ROS callbacks run on the executor thread, the simulation loop on the main one

        grid = Grid.load(grid_file)
        fine = FineMap.load(fine_file) if Path(fine_file).exists() else None
        geom = robot_geometry(measured)
        names = [f"{cfg['robots']['name_prefix']}{i}" for i in range(n)]
        d = measured["derived"]
        self.world = MockWorld(grid, geom, names, cfg["stand"], fine, wheel_radius=d["wheel_radius"],
                               wheel_base=d["wheel_base"], vel_tau=vel_tau)

        # refuse to run next to another sim (a second mock or Isaac Sim): two /clock and odom sources make every
        # controller fail in confusing ways
        t_wait = time.monotonic() + 1.5
        while time.monotonic() < t_wait and self.count_publishers("/clock") == 0:
            time.sleep(0.1)
        if self.count_publishers("/clock") > 0:
            raise RuntimeError("another simulator already publishes /clock on this ROS domain")
        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        self.grid_pub = self.create_publisher(GridInfo, "/warehouse/grid", latched_qos())
        self.grid_pub.publish(grid_to_msg(grid, names, geom.centre_offset))
        self.scene_pub = self.create_publisher(String, "/mock/scene", 10)
        self.contact_pub = self.create_publisher(String, "/mock/contacts", 100)
        self.odom_pub, self.joint_pub = {}, {}
        for name in names:
            self.odom_pub[name] = self.create_publisher(Odometry, f"/{name}/odom", 10)
            self.joint_pub[name] = self.create_publisher(JointState, f"/{name}/joint_states", 10)
            self.create_subscription(Twist, f"/{name}/cmd_vel", lambda m, n=name: self._cmd(n, m), 10)
            self.create_subscription(JointState, f"/{name}/lift_cmd", lambda m, n=name: self._lift(n, m), 10)
        self.create_service(SpawnOrder, "/scene/spawn_order", self._guarded(self._spawn))
        self.create_service(Pickup, "/scene/pickup", self._guarded(self._pickup))
        self.create_service(Release, "/scene/release", self._guarded(self._release))
        self.get_logger().info(f"mock_sim: {n} robots, rate {self.rate}x, dt {self.dt}s, "
                               f"collisions {'on' if self.check and fine is not None else 'robots/stands only'}")

    # ---- callbacks (executor thread)
    def _cmd(self, name: str, m: Twist) -> None:
        with self.lock:
            self.world.set_cmd(name, m.linear.x, m.angular.z)

    def _lift(self, name: str, m: JointState) -> None:
        if "lift_joint" in m.name and m.position:
            with self.lock:
                self.world.set_lift(name, m.position[list(m.name).index("lift_joint")])

    def _spawn(self, req, resp):
        with self.lock:
            resp.ok, resp.message = self.world.spawn_order(req.order_id, int(req.cell))
        self._log_service("spawn_order", f"{req.order_id}@{req.cell}", resp)
        return resp

    def _pickup(self, req, resp):
        with self.lock:
            resp.ok, resp.message = self.world.pickup(req.robot, req.order_id)
        self._log_service("pickup", f"{req.robot}/{req.order_id}", resp)
        return resp

    def _release(self, req, resp):
        with self.lock:
            resp.ok, resp.message = self.world.release(req.robot)
        self._log_service("release", req.robot, resp)
        return resp

    def _log_service(self, what: str, arg: str, resp) -> None:
        # one call site per severity: rclpy refuses a logging call site whose severity changes between calls
        if resp.ok:
            self.get_logger().info(f"{what}({arg}): {resp.message}")
        else:
            self.get_logger().warning(f"{what}({arg}): {resp.message}")

    def _guarded(self, fn):
        """Service callback wrapper: an exception is logged and answered, it must not kill the executor thread."""
        def cb(req, resp):
            try:
                return fn(req, resp)
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f"{fn.__name__} failed: {e!r}")
                resp.ok, resp.message = False, f"internal error: {e!r}"
                return resp
        return cb

    # ---- publishing
    def publish_state(self) -> None:
        w = self.world
        st = stamp(w.t)
        self.clock_pub.publish(Clock(clock=st))
        for name, r in w.robots.items():
            o = Odometry()
            o.header.stamp, o.header.frame_id, o.child_frame_id = st, "world", f"{name}/base_link"
            o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = r.x, r.y, 0.08
            o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(r.yaw / 2), math.cos(r.yaw / 2)
            o.twist.twist.linear.x, o.twist.twist.angular.z = r.v, r.w
            self.odom_pub[name].publish(o)
            j = JointState()
            j.header.stamp = st
            j.name = ["left_wheel_joint", "right_wheel_joint", "lift_joint"]
            j.position = [r.wheel_l, r.wheel_r, r.lift_q]
            wl = (r.v - r.w * w.wheel_base / 2) / w.wheel_radius
            wr = (r.v + r.w * w.wheel_base / 2) / w.wheel_radius
            j.velocity = [wl, wr, 0.0]
            self.joint_pub[name].publish(j)

    def run(self) -> None:
        """Simulation loop on the calling thread; ROS callbacks on a background executor thread."""
        executor = self._executor = SingleThreadedExecutor()
        executor.add_node(self)

        def spin() -> None:
            try:
                executor.spin()
            except ExternalShutdownException:  # SIGINT / SIGTERM: rclpy shut the context down
                pass
            except Exception:  # noqa: BLE001  the executor was shut down under a waiting spin
                if rclpy.ok():
                    raise

        spinner = self._spinner = threading.Thread(target=spin, daemon=True)
        spinner.start()
        w = self.world
        wall0, sim0 = time.monotonic(), w.t
        next_check, next_scene = 0.0, 0.0
        while rclpy.ok():
            with self.lock:
                w.step(self.dt)
                try:
                    self.publish_state()
                except Exception:  # context shut down between the check and the publish
                    if not rclpy.ok():
                        break
                    raise
                new = w.check_collisions() if self.check and w.t >= next_check else []
                if self.check and w.t >= next_check:
                    next_check = w.t + 0.1
                scene = json.dumps(w.scene_dict()) if w.t >= next_scene else None
            for c in new:
                self.get_logger().warning(f"contact {c.kind}: {c.a} / {c.b} at t={c.t:.2f}")
                self.contact_pub.publish(String(data=json.dumps(c.__dict__)))
            if scene is not None:
                next_scene = w.t + 0.5
                self.scene_pub.publish(String(data=scene))
            if self.rate > 0:
                ahead = (w.t - sim0) / self.rate - (time.monotonic() - wall0)
                if ahead > 0:
                    time.sleep(ahead)

    def write_summary(self) -> None:
        w = self.world
        self.out.mkdir(exist_ok=True)
        summary = {"sim_time": round(w.t, 2), "contacts": [c.__dict__ for c in w.events]}
        (self.out / "mock_contacts.json").write_text(json.dumps(summary, indent=1))


def main(args=None) -> None:
    rclpy.init(args=args)
    try:
        node = MockSim()
    except RuntimeError as e:
        print(f"[mock_sim] {e}", flush=True)
        rclpy.shutdown()
        raise SystemExit(2)
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl+C must not interrupt the cleanup
        node.write_summary()
        # stop the executor thread before the node goes away (destroying it under a spinning executor aborts)
        ex, th = getattr(node, "_executor", None), getattr(node, "_spinner", None)
        if ex is not None:
            ex.shutdown(timeout_sec=1.0)
        if th is not None:
            th.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
