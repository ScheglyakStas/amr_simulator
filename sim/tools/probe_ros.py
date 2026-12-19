"""ROS phase of the M0 probe (imported by probe_assets.py inside a running SimulationApp).

Checks that rclpy works inside the Kit process (publish + subscribe in one process), which ROS libraries Kit uses,
that the isaacsim.ros2.bridge extension enables with that environment, and that amr_swarm_interfaces imports.
Run through sim/isaac_python.sh: Kit's Python 3.12 uses Isaac Sim's bundled ROS 2 Lyrical rclpy and the Python 3.12
interface build in install_isaac/ (the system Lyrical on Ubuntu 26.04 is built for Python 3.14).
"""

from __future__ import annotations

import os
import sys
import time


def phase_ros() -> dict:
    out: dict = {
        "python": sys.version.split()[0],
        "ROS_DISTRO": os.environ.get("ROS_DISTRO"),
        "RMW_IMPLEMENTATION": os.environ.get("RMW_IMPLEMENTATION"),
        "ROS_DOMAIN_ID": os.environ.get("ROS_DOMAIN_ID"),
        "ROS_AUTOMATIC_DISCOVERY_RANGE": os.environ.get("ROS_AUTOMATIC_DISCOVERY_RANGE"),
        "uses_system_ros_libs": "/opt/ros" in os.environ.get("LD_LIBRARY_PATH", ""),
    }
    from isaacsim.core.experimental.utils.app import enable_extension

    out["ros2_bridge_enabled"] = bool(enable_extension("isaacsim.ros2.bridge") is not False)
    try:
        import rclpy
        from std_msgs.msg import String

        out["rclpy_file"] = rclpy.__file__
        rclpy.init()
        node = rclpy.create_node("m0_probe")
        got = []
        node.create_subscription(String, "/m0_probe", lambda m: got.append(m.data), 10)
        pub = node.create_publisher(String, "/m0_probe", 10)
        t0 = time.time()
        while not got and time.time() - t0 < 5.0:
            pub.publish(String(data="hello"))
            rclpy.spin_once(node, timeout_sec=0.1)
        out["pubsub_roundtrip"] = bool(got)
        out["roundtrip_s"] = round(time.time() - t0, 3)
        try:
            import amr_swarm_interfaces  # noqa: F401
            out["amr_swarm_interfaces"] = "importable"
        except ImportError:
            out["amr_swarm_interfaces"] = "not built yet"
        node.destroy_node()
        rclpy.shutdown()
    except Exception as e:  # report instead of failing the probe
        out["rclpy_error"] = repr(e)
    return out
