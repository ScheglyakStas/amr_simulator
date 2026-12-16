"""fleet_planner: the central planner of ``--algo cbs`` (assignment + Conflict-Based Search for the whole fleet).

    python3 -m amr_swarm.nodes.fleet_planner --ros-args -p use_sim_time:=true -p cbs_w:=1.2 -p cbs_budget:=1.0

A planning **round** replans every robot from a common step ``t_r = now + H`` (the commit horizon: every robot keeps
its current plan up to ``t_r``, so the new plans can be computed and delivered in time):

1. Each robot's state at ``t_r`` comes from its current plan (/fleet/paths), its load from /fleet/state plus the
   lift actions it will still execute before ``t_r``.
2. **Assignment** (Hungarian method): robots that do not carry a pallet x orders that are not picked yet. Cost =
   steps robot -> pickup -> its own offload (relaxed distances), minus a small bonus for keeping the current
   assignment. Pairs the battery cannot cover (reachability rule) are forbidden. Robots without an order go home
   (where they also charge).
3. **Paths**: CBS (``core.cbs``, focal search with suboptimality ``cbs_w``) over all robots, warm-started with the
   current plans of robots whose goals did not change, within ``cbs_budget`` seconds; then prioritized planning;
   if both fail the robots keep their current plans and the round is retried.
4. The plans (from ``t_r`` on) go out on /fleet/plans (PlanArray, ``round`` = round number); assignments changes
   go to the manager as ASSIGNED / UNASSIGNED events.

Rounds run when something changed (orders, pickups, deliveries, a robot whose plan ends before its goal, a robot that
is blocked or lagging) and at least every ``cbs_period`` steps, but only once every robot has adopted the previous
round (or after a timeout). ``H`` adapts to the time a round takes on the sim clock.
"""

from __future__ import annotations

import json
import math
import signal
import time

import rclpy
from amr_swarm_interfaces.msg import Epoch, GridInfo, OrderArray, OrderEvent, Plan as PlanMsg, PlanArray, RobotState
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from ..config import load_demo, workspace
from ..core.actions import PICKUP_HEADINGS, Act, Navigator, State, relaxed
from ..core.assignment import FORBIDDEN, hungarian
from ..core.battery import BatteryModel
from ..core.cbs import AgentTask, Infeasible, plan_fleet
from ..core.cpu_meter import CpuMeter
from ..core.geometry import E
from ..core.plan import Plan, find_conflicts
from ..core.st_astar import Goal
from ..ros_conv import latched_qos, msg_to_grid, msg_to_plan, plan_to_msg, stamp

KEEP_BONUS = 3.0  # steps: hysteresis for keeping a robot's current order


class FleetPlanner(Node):
    def __init__(self):
        super().__init__("fleet_planner")
        cfg = load_demo(workspace())
        b = cfg["battery"]
        self.batt = BatteryModel(b["move_cost"], b["turn_cost"], b["reserve"], charge_rate=b.get("charge_rate", 0.25))
        self.w = float(self.declare_parameter("cbs_w", 1.2).value)
        self.budget = float(self.declare_parameter("cbs_budget", 1.0).value)
        self.period = int(self.declare_parameter("cbs_period", 10).value)
        self.h_min = int(self.declare_parameter("cbs_commit", 2).value)
        self.grid = None
        self.names: list[str] = []
        self.epoch: Epoch | None = None
        self.states: dict[str, RobotState] = {}
        self.paths: dict[str, PlanMsg] = {}
        self.orders: dict = {}
        self.assign: dict[str, str] = {}      # robot -> order it was sent to pick up (not yet picked)
        self.goal_key: dict[str, tuple] = {}  # robot -> goals of the last round (warm start if unchanged)
        self.round = 0
        self.t_published = -1e9   # wall time of the last round's publication
        self.k_last = -10 ** 9
        self.dirty = True
        self.retry_after = 0.0
        self.horizon = self.h_min
        self.round_wall = 0.3     # running estimate of a round's wall time [s]
        self.rate = 1.0           # sim seconds per wall second (estimated)
        self._rate_ref: tuple[float, float] | None = None
        self.cpu = CpuMeter()  # CPU time of every planner callback (benchmarks: /metrics/coord)
        self.metrics_pub = self.create_publisher(String, "/metrics/coord", 10)
        self.create_timer(5.0, self._publish_metrics)
        self.stats = {"rounds": 0, "cbs": 0, "prioritized": 0, "failed": 0, "late": 0, "max_round_s": 0.0}
        self._navs: dict = {}

        self.plans_pub = self.create_publisher(PlanArray, "/fleet/plans", QoSProfile(
            depth=5, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE))
        self.event_pub = self.create_publisher(OrderEvent, "/orders/events", 50)
        self.create_subscription(GridInfo, "/warehouse/grid", self.cpu.wrap(self._on_grid), latched_qos())
        self.create_subscription(Epoch, "/fleet/epoch", self.cpu.wrap(self._on_epoch), latched_qos())
        self.create_subscription(RobotState, "/fleet/state", self.cpu.wrap(self._on_state), 200)
        self.create_subscription(PlanMsg, "/fleet/paths", self.cpu.wrap(self._on_path), QoSProfile(
            depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(OrderArray, "/orders", self.cpu.wrap(self._on_orders), latched_qos())
        self.create_subscription(OrderEvent, "/orders/events", self.cpu.wrap(self._on_event), 100)
        self.create_timer(0.1, self.cpu.wrap(self._tick))
        self.create_timer(30.0, self._log_stats)
        self.get_logger().info(f"fleet planner: CBS w={self.w}, budget {self.budget}s, period {self.period} steps")

    # ---- inputs
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_grid(self, m: GridInfo) -> None:
        if self.grid is None:
            self.grid, self.names, _ = msg_to_grid(m)
            self.hnav = relaxed(self.grid)
            self.private = set(self.grid.homes) | set(self.grid.offloads)

    def _on_epoch(self, m: Epoch) -> None:
        self.epoch = m
        self.dirty = True

    def _on_state(self, m: RobotState) -> None:
        old = self.states.get(m.name)
        self.states[m.name] = m
        if old is None or m.lag >= 2.0 and old.lag < 2.0 or m.loaded != old.loaded or m.status != old.status:
            self.dirty = True

    def alive(self) -> list[str]:
        """Robots the planner plans for: all but the killed ones (those are static obstacles)."""
        return [n for n in self.names if self.states.get(n) is None or self.states[n].status != "KILLED"]

    def dead_cells(self) -> frozenset[int]:
        return frozenset(int(c) for st in self.states.values() if st.status == "KILLED" for c in st.blocked_cells)

    def _on_path(self, m: PlanMsg) -> None:
        self.paths[m.agent] = m

    def _on_orders(self, m: OrderArray) -> None:
        new = {o.id: o for o in m.orders}
        if {k for k, o in new.items() if o.state == "OPEN"} != {k for k, o in self.orders.items()
                                                                 if o.state == "OPEN"}:
            self.dirty = True
        self.orders = new

    def _on_event(self, m: OrderEvent) -> None:
        if m.event in ("PICKED", "DELIVERED", "UNASSIGNED", "FAILED"):
            self.dirty = True
            if m.event in ("PICKED", "UNASSIGNED") and self.assign.get(m.robot) == m.order_id:
                self.assign.pop(m.robot, None)

    # ---- clock
    def step_at(self, t: float) -> int:
        return int(math.floor((t - self.epoch.t0) / self.epoch.step_time + 1e-9))

    def _update_rate(self) -> None:
        w, s = time.monotonic(), self.now()
        if self._rate_ref is None:
            self._rate_ref = (w, s)
            return
        dw, ds = w - self._rate_ref[0], s - self._rate_ref[1]
        if dw > 2.0:
            self.rate = 0.7 * self.rate + 0.3 * max(0.05, ds / dw)
            self._rate_ref = (w, s)

    # ---- main loop
    def _tick(self) -> None:
        if self.grid is None or self.epoch is None or len(self.states) < len(self.names):
            return
        self._update_rate()
        t = self.now()
        if t < self.epoch.t0 - self.epoch.step_time:
            return
        k = self.step_at(t)
        acked = all(int(self.paths[n].round) == self.round for n in self.alive() if n in self.paths)
        if self.round and not acked and time.monotonic() - self.t_published < 3.0:
            return  # wait until every robot adopted the last round
        if time.monotonic() < self.retry_after:
            return
        if not self.dirty and k - self.k_last < self.period and not self._plan_ending(k):
            return
        self._run_round(k)

    def _plan_ending(self, k: int) -> bool:
        """A robot whose plan ends (or that is stuck) away from where it should be."""
        for n in self.alive():
            p = self.paths.get(n)
            st = self.states.get(n)
            if p is None or st is None:
                return True
            if st.lag >= 2.0:
                return True
            end = int(p.cells[-1])
            if p.t0 + len(p.actions) <= k + self.horizon + 1 and end != self.grid.homes[self.names.index(n)] \
                    and (self.assign.get(n) or st.loaded or end not in self.private):
                return True
        return False

    def navigator(self, robot: str, target: int | None) -> Navigator:
        i = self.names.index(robot)
        stands = frozenset(o.cell for o in self.orders.values() if o.state in ("OPEN", "ASSIGNED"))
        own = {self.grid.homes[i], self.grid.offloads[i]}
        blocked = frozenset((self.private - own) | (stands - ({target} if target is not None else set())))
        blocked |= self.dead_cells()
        key = (blocked, stands)
        nav = self._navs.get(key)
        if nav is None:
            if len(self._navs) > 200:
                self._navs.clear()
            nav = self._navs[key] = Navigator(self.grid, blocked, stands | frozenset(self.grid.offloads))
        return nav

    def _robot_at(self, n: str, t_r: int):
        """(state at t_r, loaded at t_r, order carried or being fetched at t_r, current plan, battery estimate)."""
        pm = self.paths.get(n)
        st = self.states[n]
        i = self.names.index(n)
        plan = msg_to_plan(pm) if pm is not None else Plan.stay(n, 0, State(self.grid.homes[i], E))
        s = plan.state_at(t_r)
        loaded = bool(st.loaded)
        order = st.order_id or (pm.order_id if pm is not None else "")
        first = int(st.executing) if st.executing >= 0 else int(st.progress)
        spent = 0.0
        for kk in range(max(first, plan.t0), min(t_r, plan.t_end)):
            a = plan.action_at(kk)
            spent += self.batt.action_cost(a)
            if a == Act.LIFT_UP:
                loaded = True
            elif a == Act.LIFT_DOWN:
                loaded, order = False, ""
        return s, loaded, order, plan, float(st.battery) - spent

    def _run_round(self, k: int) -> None:
        t_wall = time.monotonic()
        T = self.epoch.step_time
        # commit horizon: the round's wall time on the sim clock, plus one step of margin
        self.horizon = max(self.h_min, int(math.ceil(self.round_wall * 1.5 * self.rate / T)) + 1)
        t_r = k + self.horizon
        g = self.grid
        alive = self.alive()
        for n in alive:  # a robot executing beyond t_r (should not happen): move t_r
            st = self.states[n]
            t_r = max(t_r, int(st.executing) + 1 if st.executing >= 0 else int(st.progress))
        info = {n: self._robot_at(n, t_r) for n in alive}
        carried = {info[n][2] for n in alive if info[n][1]}
        dead = self.dead_cells()
        open_orders = [o for o in self.orders.values() if o.state in ("OPEN", "ASSIGNED") and o.id not in carried
                       and o.cell not in dead]
        # only active robots take orders; deactivating / inactive ones go home (and stay there)
        free = [n for n in alive if not info[n][1] and self.states[n].status == "ACTIVE"]
        # ---- assignment
        cost = []
        for n in free:
            s, _, _, _, battery = info[n]
            row = []
            i = self.names.index(n)
            inside = next((o for o in open_orders if o.cell == s.cell), None)
            for o in open_orders:
                if inside is not None and o is not inside:
                    row.append(FORBIDDEN)  # already under this order's stand at t_r: it picks this one up
                    continue
                d = self._trip(s, o.cell, i)
                if d is None or not self.batt.can_afford(battery, d[0], d[1], d[2]):
                    row.append(FORBIDDEN)
                    continue
                c = d[0] + d[1]
                if self.assign.get(n) == o.id:
                    c -= KEEP_BONUS
                if o is inside:
                    c = -1e6
                row.append(c)
            cost.append(row)
        result = hungarian(cost) if free and open_orders else [-1] * len(free)
        new_assign = {n: open_orders[j].id for n, j in zip(free, result) if j >= 0}
        # ---- goals
        by_id = {o.id: o for o in self.orders.values()}
        tasks, initial, keys = [], {}, {}
        for n in alive:
            s, loaded, order, plan, battery = info[n]
            i = self.names.index(n)
            home, off = g.homes[i], g.offloads[i]
            if loaded:
                goals = [Goal(off, frozenset({E}), Act.LIFT_DOWN), Goal(home, frozenset({E}))]
                target = by_id[order].cell if order in by_id and s.cell == by_id[order].cell else None
                key = ("deliver", order)
                prio = 2.0
            elif n in new_assign:
                o = by_id[new_assign[n]]
                goals = [Goal(o.cell, PICKUP_HEADINGS, Act.LIFT_UP), Goal(off, frozenset({E}), Act.LIFT_DOWN),
                         Goal(home, frozenset({E}))]
                target, key, prio = o.cell, ("fetch", o.id), 1.0
            else:
                goals, target, key, prio = [Goal(home, frozenset({E}))], None, ("home",), 0.0
            keys[n] = key
            tasks.append(AgentTask(n, self.navigator(n, target), s, goals, prio - 1e-3 * i, self.hnav))
            if self.goal_key.get(n) == key and plan.t_end > t_r:
                suffix = plan.suffix(t_r)
                if suffix.states[0] == s and goals[-1].reached(suffix.states[-1]):
                    initial[n] = suffix
        res = None
        for _ in range(len(alive)):
            try:
                res = plan_fleet(tasks, t_r, w=self.w, budget=self.budget, initial=initial)
                break
            except Infeasible as e:  # that robot cannot reach its goals at all: send it home, or let it wait
                a = next(x for x in tasks if x.name == e.agent)
                self.get_logger().warning(f"round {self.round + 1}: {e.agent} cannot reach {keys[e.agent]}")
                new_assign.pop(e.agent, None)
                initial.pop(e.agent, None)
                if keys[e.agent] != ("home",) and keys[e.agent][0] != "deliver":
                    a.goals = [Goal(g.homes[self.names.index(e.agent)], frozenset({E}))]
                    a.nav = self.navigator(e.agent, None)
                    keys[e.agent] = ("home",)
                else:
                    a.goals = []
                    keys[e.agent] = ("wait",)
        dt = time.monotonic() - t_wall
        self.round_wall = 0.7 * self.round_wall + 0.3 * dt
        self.stats["max_round_s"] = max(self.stats["max_round_s"], round(dt, 3))
        self.stats["rounds"] += 1
        if res is None:
            self.stats["failed"] += 1
            self.get_logger().warning(f"round at step {k}: no conflict-free plan ({dt:.2f}s); keeping current plans")
            self.retry_after = time.monotonic() + 0.5
            return
        k_after = self.step_at(self.now())
        slack = self.epoch.t0 + t_r * T - self.now()
        if k_after >= t_r or slack < 0.1 * T:
            self.stats["late"] += 1
            self.get_logger().warning(f"round took {dt:.2f}s, past its commit step {t_r}: discarded (H was "
                                      f"{self.horizon})")
            self.round_wall = max(self.round_wall, dt)
            return
        self.stats[res.method] += 1
        if find_conflicts(list(res.plans.values())):
            self.get_logger().error("planner produced conflicting plans (bug): not published")
            return
        self.round += 1
        out = PlanArray()
        out.header.stamp = stamp(self.now())
        for n in alive:
            p = res.plans.get(n) or Plan.stay(n, t_r, info[n][0])
            key = keys[n]
            order = key[1] if key[0] in ("deliver", "fetch") else ""
            purpose = {"deliver": "DELIVER", "fetch": "DELIVER", "home": "HOME", "wait": "WAIT"}[key[0]]
            out.plans.append(plan_to_msg(p, 0, order, purpose, self.round))
        self.plans_pub.publish(out)
        self.t_published = time.monotonic()
        # ---- order events for the manager
        for n in self.names:  # first all releases, then the new assignments (an order may move between robots)
            old, new = self.assign.get(n), new_assign.get(n)  # (a killed robot's order: released here)
            if old and old != new and old not in carried and old not in new_assign.values():
                self._event(old, n, "UNASSIGNED")
        for n in self.names:
            old, new = self.assign.get(n), new_assign.get(n)
            if new and new != old:
                self._event(new, n, "ASSIGNED")
        self.assign = new_assign
        self.goal_key = keys
        self.k_last, self.dirty = k, False
        if res.method != "cbs" or dt > 0.5 * self.budget:
            self.get_logger().info(f"round {self.round} at step {k} (t_r {t_r}): {res.method} {dt:.2f}s, cost "
                                   f"{res.cost} (lb {res.lower_bound}), {res.expanded} nodes, "
                                   f"{len(new_assign)} assigned {res.note}")

    def _trip(self, s: State, cell: int, i: int) -> tuple[int, int, int] | None:
        hn, g = self.hnav, self.grid
        best = None
        for h in PICKUP_HEADINGS:
            d1 = hn.distance(s, cell, frozenset({h}))
            d2 = hn.distance(State(cell, h), g.offloads[i], frozenset({E}))
            if d1 is not None and d2 is not None and (best is None or d1 + d2 < best[0] + best[1]):
                best = (d1, d2)
        d3 = hn.distance(State(g.offloads[i], E), g.homes[i], frozenset({E}))
        return None if best is None or d3 is None else (best[0], best[1], d3)

    def _event(self, order_id: str, robot: str, event: str) -> None:
        m = OrderEvent()
        m.stamp = stamp(self.now())
        m.order_id, m.robot, m.event = order_id, robot, event
        m.step = int(self.step_at(self.now()))
        self.event_pub.publish(m)

    def _log_stats(self) -> None:
        if self.stats["rounds"]:
            self.get_logger().info(f"planner stats: {self.stats}, horizon {self.horizon}, rate {self.rate:.2f}")

    def _publish_metrics(self) -> None:
        self.metrics_pub.publish(String(data=json.dumps({"node": "fleet_planner", "cpu": round(self.cpu.total, 6),
                                                         "calls": self.cpu.calls, "stats": self.stats})))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FleetPlanner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:  # noqa: BLE001  callbacks racing the shutdown (e.g. publishing on a destroyed context)
        if rclpy.ok():
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
