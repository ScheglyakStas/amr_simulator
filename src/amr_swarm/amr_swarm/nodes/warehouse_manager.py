"""warehouse_manager: the global step clock, order generation, order lifecycle and metrics.

    python3 -m amr_swarm.nodes.warehouse_manager --ros-args -p use_sim_time:=true -p order_interval:=20.0

* Waits for /warehouse/grid and a RobotState from every robot, then publishes /fleet/epoch (t0 = now + start_delay).
* Spawns orders through /scene/spawn_order at exponentially distributed intervals (mean ``order_interval`` s of sim
  time) while fewer than ``max_open`` orders are waiting; cells follow ``core.spawn`` (robots' cells and all remaining
  planned footprints of /fleet/paths are busy).
* Tracks orders from /orders/events (ASSIGNED / UNASSIGNED / PICKED / DELIVERED; a robot's previous DELIVERED order
  becomes CLEARED when it picks the next one) and serves /orders/claim (first come, OPEN only).
* Publishes /orders (OrderArray, transient local) on every change and at 1 Hz.
* Metrics: out/runs/<run>/orders.csv (one row per delivered order) and summary.json (every 30 s and at the end:
  deliveries, throughput, lead / wait times, charges, battery, lag and tracking extremes, contacts on the mock).
  After ``duration`` s of sim time (0 = never) it stops spawning, writes the summary and publishes /fleet/done.
* Plan monitor (1 Hz): the robots' current plans must be conflict-free from the next step on. A conflict that is still
  there one second later is counted (``plan_conflicts``) and logged: transient ones are a planner handing over
  (e.g. a TPTS swap whose victim has not republished yet).
* Contacts: /mock/contacts (mock sim) and /sim/contacts (Isaac Sim contact report), counted in ``contacts``.
* Benchmarks: cell moves and 90-degree turns executed by the robots (from /fleet/state), the coordination CPU time
  that agents and the CBS planner report on /metrics/coord, and timeline.csv: these counters every 10 s of sim time,
  so a measurement window can leave out the start-up.
"""

from __future__ import annotations

import csv
import json
import signal
import random
import statistics
import time

import rclpy
from amr_swarm_interfaces.msg import Epoch, GridInfo, Order, OrderArray, OrderEvent, Plan as PlanMsg, RobotState
from amr_swarm_interfaces.srv import ClaimOrder, SpawnOrder
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String

from ..config import workspace
from ..core.plan import find_conflicts
from ..core.spawn import near_cells, pick_cell
from ..ros_conv import latched_qos, msg_to_grid, msg_to_plan


TIMELINE = ["t", "spawned", "delivered", "waiting", "moves", "turns", "coord_cpu_s", "charges", "blocked_steps",
            "contacts", "plan_conflicts", "max_lag_steps"]


class WarehouseManager(Node):
    def __init__(self):
        super().__init__("warehouse_manager")
        self.step_time = float(self.declare_parameter("step_time", 3.0).value)
        self.interval = float(self.declare_parameter("order_interval", 20.0).value)
        self.max_open = int(self.declare_parameter("max_open", 0).value)  # 0 = number of robots
        self.seed = int(self.declare_parameter("seed", 1).value)
        self.start_delay = float(self.declare_parameter("start_delay", 3.0).value)
        self.duration = float(self.declare_parameter("duration", 0.0).value)
        self.algo = self.declare_parameter("algo", "solo").value
        self.home_clearance = int(self.declare_parameter("home_clearance", 4).value)  # no orders this close to a start cell
        run = self.declare_parameter("run_name", "").value or time.strftime(f"%Y%m%d-%H%M%S-{self.algo}")
        self.out = workspace() / "out" / "runs" / run
        self.out.mkdir(parents=True, exist_ok=True)
        # separate streams: the arrival times do not depend on how many cells the spawn rules had to try, so every
        # algorithm sees the same order arrival process for a given seed
        self.rng = random.Random(self.seed)
        self.rng_time = random.Random(self.seed * 7919 + 1)

        self.grid = None
        self.keep_out: frozenset[int] = frozenset()
        self.names: list[str] = []
        self.states: dict[str, RobotState] = {}
        self.plans = {}
        self.plan_meta: dict[str, tuple] = {}
        self.orders: dict[str, Order] = {}
        self.epoch: Epoch | None = None
        self.next_spawn = None
        self.spawn_pending = False
        self.n_spawned = 0
        self.done = False
        self.stats = {"charges": {}, "min_battery": 100.0, "max_lag": 0.0, "max_tracking": 0.0, "contacts": 0,
                      "max_step_error": 0.0, "max_step_yaw_error": 0.0,
                      "spawn_failures": 0, "plan_conflicts": 0, "blocked_steps": 0.0}
        self._pending_conflicts: set = set()
        self._counted_conflicts: set = set()
        self._blocked: dict[str, float] = {}
        self._last_battery: dict[str, float] = {}
        self._charging: set[str] = set()  # robots whose current home visit was counted as a charge
        self.travel = {"moves": 0, "turns": 0}
        self._pose: dict[str, tuple[int, int]] = {}  # robot -> (cell, heading) of its last state
        self.coord: dict[str, dict] = {}             # node -> latest /metrics/coord report

        self.epoch_pub = self.create_publisher(Epoch, "/fleet/epoch", latched_qos())
        self.orders_pub = self.create_publisher(OrderArray, "/orders", latched_qos())
        self.done_pub = self.create_publisher(Bool, "/fleet/done", latched_qos())
        self.create_subscription(GridInfo, "/warehouse/grid", self._on_grid, latched_qos())
        self.create_subscription(RobotState, "/fleet/state", self._on_state, 200)
        self.create_subscription(PlanMsg, "/fleet/paths", self._on_path, QoSProfile(
            depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(OrderEvent, "/orders/events", self._on_event, 200)
        self.create_subscription(String, "/mock/contacts", self._on_contact, 100)
        self.create_subscription(String, "/sim/contacts", self._on_contact, 100)
        self.create_subscription(String, "/metrics/coord", self._on_coord, 100)
        self.create_timer(1.0, self._check_plans)
        self.create_service(ClaimOrder, "/orders/claim", self._on_claim)
        self.cli_spawn = self.create_client(SpawnOrder, "/scene/spawn_order")
        self.csv_path = self.out / "orders.csv"
        with self.csv_path.open("w", newline="") as f:
            csv.writer(f).writerow(["order", "cell", "robot", "t_spawn", "t_assigned", "t_picked", "t_delivered",
                                    "wait", "lead_time"])
        self.timeline_path = self.out / "timeline.csv"
        with self.timeline_path.open("w", newline="") as f:
            csv.writer(f).writerow(TIMELINE)
        self.create_timer(10.0, self._timeline)
        self.create_timer(0.5, self._tick)
        self.create_timer(1.0, self._publish_orders)
        self.create_timer(30.0, self.write_summary)
        self.get_logger().info(f"manager: algo {self.algo}, step {self.step_time}s, order every ~{self.interval}s, "
                               f"output {self.out}")

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # ---- inputs
    def _on_grid(self, m: GridInfo) -> None:
        if self.grid is None:
            self.grid, self.names, _ = msg_to_grid(m)
            if self.max_open <= 0:
                self.max_open = len(self.names)
            self.private = set(self.grid.homes) | set(self.grid.offloads)
            starts = self.grid.homes[:len(self.names)]
            self.keep_out = near_cells(self.grid, starts, self.home_clearance) if self.home_clearance >= 0 else frozenset()
            self.get_logger().info(f"no orders within {self.home_clearance} cells of the {len(starts)} start cells "
                                   f"({len(self.keep_out)} cells)")

    def _on_state(self, m: RobotState) -> None:
        old = self.states.get(m.name)
        self.states[m.name] = m
        if m.status == "KILLED" and (old is None or old.status != "KILLED"):
            self._robot_killed(m)
        # a charge: the battery rises during a stay in the home cell (charging is gradual, counted once per stay)
        last = self._last_battery.get(m.name)
        at_home = (self.grid is not None and m.name in self.names
                   and m.cell == self.grid.homes[self.names.index(m.name)])
        if not at_home:
            self._charging.discard(m.name)
        elif last is not None and m.battery > last + 1e-3 and m.name not in self._charging:
            self._charging.add(m.name)
            self.stats["charges"][m.name] = self.stats["charges"].get(m.name, 0) + 1
        self._last_battery[m.name] = m.battery
        # travel: cell moves (grid distance, in case a state message was missed) and 90-degree turns
        prev = self._pose.get(m.name)
        if prev is not None and self.grid is not None and (int(m.cell), int(m.heading)) != prev:
            (c0, r0), (c1, r1) = self.grid.colrow(prev[0]), self.grid.colrow(int(m.cell))
            dh = (int(m.heading) - prev[1]) % 4
            self.travel["moves"] += abs(c1 - c0) + abs(r1 - r0)
            self.travel["turns"] += min(dh, 4 - dh)
        self._pose[m.name] = (int(m.cell), int(m.heading))
        self.stats["min_battery"] = min(self.stats["min_battery"], float(m.battery))
        self.stats["max_lag"] = max(self.stats["max_lag"], float(m.lag))
        self.stats["max_tracking"] = max(self.stats["max_tracking"], float(m.tracking_error))
        self.stats["max_step_error"] = max(self.stats["max_step_error"], float(m.step_error))
        self.stats["max_step_yaw_error"] = max(self.stats["max_step_yaw_error"], float(m.step_yaw_error))
        t = self.now()
        if m.mode == "BLOCKED":
            t_prev = self._blocked.get(m.name)
            if t_prev is not None and self.epoch is not None:
                self.stats["blocked_steps"] += (t - t_prev) / self.step_time
            self._blocked[m.name] = t
        else:
            self._blocked.pop(m.name, None)

    def dead_cells(self) -> frozenset[int]:
        return frozenset(int(c) for st in self.states.values() if st.status == "KILLED" for c in st.blocked_cells)

    def _robot_killed(self, m: RobotState) -> None:
        """A robot went out of service: its fetch order is reopened, orders under its body are lost (unreachable);
        the pallet it carries is reported LOST by the robot itself."""
        dead = self.dead_cells()
        for o in self.orders.values():
            if o.state == "ASSIGNED" and o.robot == m.name:
                o.state, o.robot = "OPEN", ""
                self.get_logger().warning(f"{m.name} killed: {o.id} reopened")
            if o.state in ("OPEN", "ASSIGNED") and o.cell in dead:
                o.state = "LOST"
                self.get_logger().warning(f"{o.id} at {self.grid.colrow(o.cell)} lost: blocked by killed {m.name}")
        self.get_logger().error(f"{m.name} killed at ({m.x:.2f}, {m.y:.2f}); blocking "
                                f"{[self.grid.colrow(int(c)) for c in m.blocked_cells]}")
        self._publish_orders()

    def _on_path(self, m: PlanMsg) -> None:
        self.plans[m.agent] = msg_to_plan(m)
        self.plan_meta[m.agent] = (int(m.plan_id), float(m.priority), m.purpose, int(m.round))

    def _check_plans(self) -> None:
        if self.epoch is None or len(self.plans) < 2:
            return
        k = int((self.now() - self.epoch.t0) // self.step_time)
        cells = {}
        for c in find_conflicts(list(self.plans.values()), t_from=k + 1):
            key = (min(c.a, c.b), max(c.a, c.b), c.t)
            cells[key] = c.cells
        found = set(cells)
        persistent = found & self._pending_conflicts
        for c in sorted(persistent - self._counted_conflicts):
            self.stats["plan_conflicts"] += 1
            ma, mb = self.plan_meta.get(c[0]), self.plan_meta.get(c[1])
            self.get_logger().error(f"plan conflict: {c[0]} / {c[1]} at step {c[2]} in cell "
                                    f"{self.grid.colrow(cells[c][0])} (now {k}; plan id, priority, purpose, round: "
                                    f"{c[0]} {ma}, {c[1]} {mb})")
        self._counted_conflicts |= persistent
        self._pending_conflicts = found
        if len(self._counted_conflicts) > 10000:
            self._counted_conflicts.clear()

    def _on_contact(self, m: String) -> None:
        self.stats["contacts"] += 1
        self.get_logger().error(f"contact: {m.data}")

    def _on_coord(self, m: String) -> None:
        try:
            d = json.loads(m.data)
            self.coord[str(d["node"])] = d
        except (ValueError, KeyError, TypeError):
            self.get_logger().warning(f"bad /metrics/coord message: {m.data[:80]}")

    def coord_cpu(self) -> float:
        return sum(float(d.get("cpu", 0.0)) for d in self.coord.values())

    def _on_event(self, m: OrderEvent) -> None:
        o = self.orders.get(m.order_id)
        if o is None:
            self.get_logger().warning(f"event {m.event} for unknown order {m.order_id}")
            return
        t = self.now()
        if m.event == "ASSIGNED" and o.state in ("OPEN", "ASSIGNED"):
            o.state, o.robot = "ASSIGNED", m.robot
            o.t_assigned = o.t_assigned or t
        elif m.event == "UNASSIGNED" and o.state == "ASSIGNED" and o.robot == m.robot:
            o.state, o.robot = "OPEN", ""
        elif m.event == "PICKED":
            for other in self.orders.values():  # this robot's previous pallet is deleted by the pickup
                if other.robot == m.robot and other.state == "DELIVERED":
                    other.state = "CLEARED"
            o.state, o.robot, o.t_picked = "PICKED", m.robot, t
            o.t_assigned = o.t_assigned or t
        elif m.event == "LOST":
            o.state, o.robot = "LOST", m.robot
            self.get_logger().warning(f"{o.id} lost: on killed robot {m.robot}")
        elif m.event == "DELIVERED":
            o.state, o.t_delivered = "DELIVERED", t
            with self.csv_path.open("a", newline="") as f:
                csv.writer(f).writerow([o.id, o.cell, o.robot, round(o.t_spawn, 3), round(o.t_assigned, 3),
                                        round(o.t_picked, 3), round(t, 3), round(o.t_assigned - o.t_spawn, 3),
                                        round(t - o.t_spawn, 3)])
            self.get_logger().info(f"delivered {o.id} by {o.robot} in {t - o.t_spawn:.1f}s")
        else:
            self.get_logger().warning(f"ignored event {m.event} for {o.id} ({o.state}, {o.robot}) from {m.robot}")
        self._publish_orders()

    def _on_claim(self, req, resp):
        o = self.orders.get(req.order_id)
        if o is None:
            resp.ok, resp.message = False, "unknown order"
        elif o.state != "OPEN":
            resp.ok, resp.message = False, f"order is {o.state} ({o.robot})"
        else:
            o.state, o.robot, o.t_assigned = "ASSIGNED", req.robot, self.now()
            resp.ok, resp.message = True, "ok"
            self._publish_orders()
        return resp

    # ---- main loop
    def _tick(self) -> None:
        if self.grid is None:
            return
        t = self.now()
        if self.epoch is None:
            if all(n in self.states for n in self.names) and t > 0:
                e = Epoch()
                e.t0 = float(int(t + self.start_delay) + 1)
                e.step_time = self.step_time
                e.algo, e.robots, e.seed = self.algo, len(self.names), self.seed
                e.order_interval, e.duration = self.interval, self.duration
                self.epoch = e
                self.epoch_pub.publish(e)
                self.next_spawn = e.t0
                self.get_logger().info(f"epoch t0 = {e.t0}s, step {self.step_time}s, {len(self.names)} robots")
            return
        if self.duration > 0 and t >= self.epoch.t0 + self.duration and not self.done:
            self.done = True
            self.write_summary()
            self.done_pub.publish(Bool(data=True))
            self.get_logger().info("\n" + self.summary_text())
            self.get_logger().info(f"duration reached: {self.summary()['delivered']} orders delivered")
            return
        if self.done or self.spawn_pending or t < self.next_spawn:
            return
        waiting = sum(1 for o in self.orders.values() if o.state in ("OPEN", "ASSIGNED"))
        if waiting >= self.max_open:
            return
        self._spawn(t)

    def _busy_cells(self) -> set[int]:
        busy = {int(s.cell) for s in self.states.values()}
        k_now = int((self.now() - self.epoch.t0) // self.step_time)
        for name, p in self.plans.items():
            prog = int(self.states[name].progress) if name in self.states else p.t0
            for k in range(max(p.t0, min(prog, k_now)), p.t_end):
                busy.update(p.footprints[k - p.t0])
            busy.add(p.states[-1].cell)
        return busy

    def _spawn(self, t: float) -> None:
        stands = {o.cell for o in self.orders.values() if o.state in ("OPEN", "ASSIGNED")}
        cell = pick_cell(self.grid, self.rng, self.private, stands, self._busy_cells(), dead=self.dead_cells(),
                         keep_out=self.keep_out)
        if cell is None:
            self.stats["spawn_failures"] += 1
            self.next_spawn = t + 2.0
            return
        if not self.cli_spawn.service_is_ready():
            self.next_spawn = t + 1.0
            return
        oid = f"o{self.n_spawned:04d}"
        self.spawn_pending = True
        fut = self.cli_spawn.call_async(SpawnOrder.Request(order_id=oid, cell=int(cell)))

        def done(f, oid=oid, cell=cell):
            self.spawn_pending = False
            r = f.result()
            now = self.now()
            if r is not None and r.ok:
                self.n_spawned += 1
                self.orders[oid] = Order(id=oid, cell=int(cell), state="OPEN", robot="", t_spawn=now)
                self._publish_orders()
                self.next_spawn = now + self.rng_time.expovariate(1.0 / self.interval)
                self.get_logger().info(f"order {oid} at {self.grid.colrow(cell)}")
            else:
                self.stats["spawn_failures"] += 1
                self.get_logger().warning(f"spawn {oid} failed: {r.message if r else 'no response'}")
                self.next_spawn = now + 2.0

        fut.add_done_callback(done)

    def _publish_orders(self) -> None:
        m = OrderArray()
        m.header.stamp = self.get_clock().now().to_msg()
        m.orders = [o for o in self.orders.values() if o.state != "CLEARED"] + \
            [o for o in self.orders.values() if o.state == "CLEARED"][-20:]
        self.orders_pub.publish(m)

    # ---- metrics
    def summary(self) -> dict:
        t = self.now()
        delivered = [o for o in self.orders.values() if o.t_delivered > 0]
        lead = [o.t_delivered - o.t_spawn for o in delivered]
        wait = [o.t_assigned - o.t_spawn for o in delivered if o.t_assigned > 0]
        span = max(1e-9, t - self.epoch.t0) if self.epoch else 1e-9
        q = (lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))] if xs else None)
        return {
            "algo": self.algo, "robots": len(self.names), "step_time": self.step_time, "seed": self.seed,
            "sim_time": round(span, 1), "spawned": self.n_spawned, "delivered": len(delivered),
            "open": sum(1 for o in self.orders.values() if o.state in ("OPEN", "ASSIGNED")),
            "throughput_per_hour": round(3600.0 * len(delivered) / span, 2),
            "lead_time_mean": round(statistics.mean(lead), 1) if lead else None,
            "lead_time_p95": round(q(lead, 0.95), 1) if lead else None,
            "wait_mean": round(statistics.mean(wait), 1) if wait else None,
            "charges": sum(self.stats["charges"].values()), "charges_by_robot": self.stats["charges"],
            "min_battery": round(self.stats["min_battery"], 2), "max_lag_steps": self.stats["max_lag"],
            "max_tracking_error": round(self.stats["max_tracking"], 4),
            "max_step_end_error": round(self.stats["max_step_error"], 4),
            "max_step_end_yaw_deg": round(self.stats["max_step_yaw_error"], 2), "contacts": self.stats["contacts"],
            "lost": sum(1 for o in self.orders.values() if o.state == "LOST"),
            "killed": sorted(n for n, st in self.states.items() if st.status == "KILLED"),
            "inactive": sorted(n for n, st in self.states.items() if st.status in ("INACTIVE", "DEACTIVATING")),
            "spawn_failures": self.stats["spawn_failures"], "plan_conflicts": self.stats["plan_conflicts"],
            "blocked_robot_steps": round(self.stats["blocked_steps"], 1),
            "moves": self.travel["moves"], "turns": self.travel["turns"],
            "coord_cpu_s": round(self.coord_cpu(), 3),
            "coord_calls": sum(int(d.get("calls", 0)) for d in self.coord.values()),
            "planner_stats": self.coord.get("fleet_planner", {}).get("stats", {}),
        }

    def _timeline(self) -> None:
        """Cumulative counters every 10 s of sim time (benchmarks take differences over a window)."""
        if self.epoch is None:
            return
        t = self.now() - self.epoch.t0
        row = [round(t, 2), self.n_spawned, sum(1 for o in self.orders.values() if o.t_delivered > 0),
               sum(1 for o in self.orders.values() if o.state in ("OPEN", "ASSIGNED")),
               self.travel["moves"], self.travel["turns"], round(self.coord_cpu(), 4),
               sum(self.stats["charges"].values()), round(self.stats["blocked_steps"], 2), self.stats["contacts"],
               self.stats["plan_conflicts"], round(self.stats["max_lag"], 3)]
        with self.timeline_path.open("a", newline="") as f:
            csv.writer(f).writerow(row)

    def summary_text(self) -> str:
        """The run summary as a small table (printed when the run ends and at shutdown)."""
        d = self.summary()

        def fmt(v) -> str:
            return "-" if v is None else f"{v} s"

        lines = [
            f"run summary: {d['algo']}, {d['robots']} robots, seed {d['seed']}, {d['sim_time']:.0f} s sim time",
            f"  orders     spawned {d['spawned']}, delivered {d['delivered']}, waiting {d['open']}, lost {d['lost']}",
            f"  robots     killed {', '.join(d['killed']) or '-'}, inactive {', '.join(d['inactive']) or '-'}",
            f"  throughput {d['throughput_per_hour']:.1f} / h, lead time mean {fmt(d['lead_time_mean'])}, "
            f"p95 {fmt(d['lead_time_p95'])}, wait for a robot {fmt(d['wait_mean'])}",
            f"  battery    {d['charges']} charges, lowest {d['min_battery']:.1f} %",
            f"  execution  max lag {d['max_lag_steps']:.2f} steps, blocked {d['blocked_robot_steps']} robot-steps, "
            f"step-end error <= {d['max_step_end_error'] * 100:.1f} cm / {d['max_step_end_yaw_deg']:.1f} deg",
            f"  safety     contacts {d['contacts']}, plan conflicts {d['plan_conflicts']}",
            f"  files      {self.out}",
        ]
        return "\n".join(lines)

    def write_summary(self) -> None:
        if self.epoch is None:
            return
        (self.out / "summary.json").write_text(json.dumps(self.summary(), indent=1))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WarehouseManager()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:  # noqa: BLE001  callbacks racing the shutdown (e.g. publishing on a destroyed context)
        if rclpy.ok():
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl+C must not interrupt the cleanup
        node.write_summary()
        if node.epoch is not None and not node.done:
            print("[warehouse_manager] " + node.summary_text(), flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
