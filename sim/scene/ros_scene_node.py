"""rclpy node living inside the Kit process, spun from the main loop (``spin_once`` per frame), so the service
callbacks, which edit USD, run on Kit's main thread.

Publishes ``/warehouse/grid`` (amr_swarm_interfaces/GridInfo, transient local) once and serves ``/scene/spawn_order``,
``/scene/pickup`` and ``/scene/release`` (implemented by ``scene_services.SceneServices``); publishes the contact
monitor's reports on ``/sim/contacts``.
"""

from __future__ import annotations


class SceneNode:
    def __init__(self, grid, robot_names: list[str], centre_offset: float, services=None):
        import rclpy
        from amr_swarm.ros_conv import grid_to_msg, latched_qos
        from amr_swarm_interfaces.msg import GridInfo
        from amr_swarm_interfaces.srv import Pickup, Release, SpawnOrder

        if not rclpy.ok():
            rclpy.init()
        self._rclpy = rclpy
        self.node = rclpy.create_node("warehouse_sim")
        self.grid_pub = self.node.create_publisher(GridInfo, "/warehouse/grid", latched_qos())
        self.grid_msg = grid_to_msg(grid, robot_names, centre_offset)  # same message as the mock sim's
        self.grid_pub.publish(self.grid_msg)
        self.services = services
        from std_msgs.msg import String
        self._String = String
        self.contact_pub = self.node.create_publisher(String, "/sim/contacts", 100)
        if services is not None:
            self.node.create_service(SpawnOrder, "/scene/spawn_order", self._guard(
                "spawn_order", lambda r: services.spawn_order(r.order_id, int(r.cell)), lambda r: f"{r.order_id}@{r.cell}"))
            self.node.create_service(Pickup, "/scene/pickup", self._guard(
                "pickup", lambda r: services.pickup(r.robot, r.order_id), lambda r: f"{r.robot}/{r.order_id}"))
            self.node.create_service(Release, "/scene/release", self._guard(
                "release", lambda r: services.release(r.robot), lambda r: r.robot))

    def _guard(self, what, fn, describe):
        log = self.node.get_logger()

        def cb(req, resp):
            try:
                resp.ok, resp.message = fn(req)
            except Exception as e:  # noqa: BLE001  (an exception must not take the scene node down)
                import traceback
                traceback.print_exc()
                resp.ok, resp.message = False, f"internal error: {e!r}"
            if resp.ok:
                log.info(f"{what}({describe(req)}): {resp.message}")
            else:
                log.warning(f"{what}({describe(req)}): {resp.message}")
            return resp
        return cb

    def publish_contact(self, text: str) -> None:
        if self._rclpy.ok():
            self.contact_pub.publish(self._String(data=text))

    def spin_once(self, max_callbacks: int = 20) -> bool:
        """Handle up to ``max_callbacks`` pending callbacks (one ``spin_once`` handles a single one). Returns False
        once ROS has been shut down (Ctrl+C: rclpy's own SIGINT handler shuts the context down)."""
        from rclpy.executors import ExternalShutdownException

        for _ in range(max_callbacks):
            if not self._rclpy.ok():
                return False
            try:
                self._rclpy.spin_once(self.node, timeout_sec=0.0)
            except (ExternalShutdownException, self._rclpy._rclpy_pybind11.RCLError):
                return False
        return True

    def shutdown(self) -> None:
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001  (context already gone)
            pass
        if self._rclpy.ok():
            self._rclpy.shutdown()
