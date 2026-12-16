"""``cbs``: the robot side of the centralized algorithm. The fleet_planner node assigns orders and plans every path
(Conflict-Based Search); the robot only adopts its part of each round (/fleet/plans) and reports failures.

A round's plan for this robot starts at the round's commit step, from the state the robot's current plan reaches
there, so adopting it keeps everything the robot is already committed to. The robot echoes the round number in
its published path; the planner starts the next round only once every robot has done so.
"""

from __future__ import annotations

from amr_swarm_interfaces.msg import PlanArray
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from ..ros_conv import msg_to_plan
from .base import Strategy


class Central(Strategy):
    name = "cbs"

    def __init__(self, agent):
        super().__init__(agent)
        self.round = 0
        agent.create_subscription(PlanArray, "/fleet/plans", agent.coord_cpu.wrap(self._on_plans), QoSProfile(
            depth=5, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE))

    def _on_plans(self, m: PlanArray) -> None:
        a = self.agent
        if a.ex is None or a.ex.epoch_t0 is None or a.killed:
            return
        for pm in m.plans:
            if pm.agent != a.name or pm.round <= self.round:
                continue
            plan = msg_to_plan(pm)
            ok, msg = a.adopt(plan, pm.purpose, pm.order_id, round_=pm.round)
            if ok:
                self.round = pm.round
            else:
                a.log_warn(f"round {pm.round}: cannot adopt ({msg}); keeping the current plan")
                a._publish_plan()  # the old round number tells the planner to replan

    def on_event(self, ev) -> None:
        a = self.agent
        if ev.kind == "pickup_failed":
            a.log_warn(f"pickup failed: {ev.data.get('message')}")
            if ev.data.get("order_id"):
                a.publish_event(ev.data["order_id"], "UNASSIGNED")
        elif ev.kind == "release_failed":
            a.log_error(f"release failed: {ev.data.get('message')}")
        elif ev.kind == "aborted":
            a._publish_plan()
        elif ev.kind == "battery_empty":
            a.log_error("battery empty")
