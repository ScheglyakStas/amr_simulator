"""Check that the Isaac Sim contact monitor reports collisions: drives robot r1 open loop backwards into the west
wall, back out, turns it to face south and drives it into r0 (r0's home is the cell south of r1's), listening on
/sim/contacts. Expects a robot-static and a robot-robot contact.

    python3 tests/live/check_contacts.py   (sim running with >= 2 robots, no agents)
"""

import json
import math
import sys
import time

import rclpy
import rclpy.parameter
from geometry_msgs.msg import Twist
from std_msgs.msg import String

rclpy.init()
node = rclpy.create_node("check_contacts", parameter_overrides=[
    rclpy.parameter.Parameter("use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True)])
got = []
node.create_subscription(String, "/sim/contacts", lambda m: got.append(json.loads(m.data)), 100)
pub = node.create_publisher(Twist, "/r1/cmd_vel", 10)
def sim_now() -> float:
    return node.get_clock().now().nanoseconds * 1e-9


def drive(v: float, w: float, seconds: float) -> None:
    """Open loop for ``seconds`` of sim time."""
    t_end = sim_now() + seconds
    while sim_now() < t_end:
        tw = Twist()
        tw.linear.x, tw.angular.z = v, w
        pub.publish(tw)
        rclpy.spin_once(node, timeout_sec=0.05)


while sim_now() <= 0.0 or pub.get_subscription_count() == 0:  # the sim must hear us before we start
    rclpy.spin_once(node, timeout_sec=0.1)
drive(0.0, 0.0, 1.0)
drive(-0.4, 0.0, 3.0)                  # into the west wall
drive(0.4, 0.0, 3.0)                   # back out
drive(0.0, -0.8, (math.pi / 2) / 0.8)  # face south (towards r0)
drive(0.0, 0.0, 1.0)
drive(0.4, 0.0, 4.0)                   # into r0
drive(0.0, 0.0, 2.0)
kinds = sorted({c["kind"] for c in got})
print(f"{len(got)} contacts: {kinds}")
for c in got[:6]:
    print("  ", c)
ok = "robot-robot" in kinds and "robot-static" in kinds
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
