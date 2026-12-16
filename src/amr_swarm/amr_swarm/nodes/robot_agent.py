"""robot_agent: one process per robot. Executes plans on the robot and runs the coordination strategy.

    python3 -m amr_swarm.nodes.robot_agent --ros-args -p name:=r0 -p algo:=solo -p use_sim_time:=true

Inputs:  /warehouse/grid, /fleet/epoch, /<name>/odom and /<name>/joint_states (newest only: the control loop runs on
         every fresh odom message, timed by its stamp), /fleet/paths and /fleet/state (other robots' plans and
         progress, for planning and the ADG guard), /orders
Outputs: /<name>/cmd_vel, /<name>/lift_cmd, /fleet/state (5 Hz and on every completed step), /fleet/paths (on every
         plan change, transient local), /orders/events
Calls:   /scene/pickup, /scene/release, /orders/claim (solo)

The coordination strategy (``algo``: cbs | tpts | cbba | solo, see ``amr_swarm.strategies``) decides what the robot
does and plans its paths with the helpers below: ``start_point`` (re-timed for a robot running late),
``reservations`` (other robots' plans, with their lag), ``plan_goals`` and ``adopt``.
"""

from __future__ import annotations

import json
import math
import signal
import time

import rclpy
from amr_swarm_interfaces.msg import Epoch, GridInfo, OrderArray, OrderEvent, Plan as PlanMsg, RobotState
from amr_swarm_interfaces.srv import ClaimOrder, Pickup, Release, RobotCommand
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from .. import strategies
from ..config import load_demo, load_measured, robot_geometry, workspace
from ..core.actions import PICKUP_HEADINGS, Act, Navigator, State, relaxed
from ..core.adg import Peer, blocker
from ..core.battery import BatteryModel
from ..core.collision import occupied_cells
from ..core.cpu_meter import CpuMeter
from ..core.executor import ExecConfig, Executor
from ..core.geometry import E
from ..core.plan import Plan
from ..core.reservations import ReservationTable
from ..core.st_astar import Goal, plan_path
from ..ros_conv import latched_qos, latest_qos, msg_to_grid, msg_to_plan, plan_to_msg, stamp, to_sec

PATHS_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class RobotAgent(Node):
    def __init__(self):
        super().__init__("robot_agent")
        ws = workspace()
        self.cfg, measured = load_demo(ws), load_measured(ws)
        self.name = self.declare_parameter("name", "r0").value
        self.algo = self.declare_parameter("algo", "solo").value
        step_time = float(self.declare_parameter("step_time", 3.0).value)
        b = self.cfg["battery"]
        self.batt = BatteryModel(b["move_cost"], b["turn_cost"], b["reserve"], charge_rate=b.get("charge_rate", 0.25))
        self.exec_cfg = ExecConfig(step_time=step_time)
        self.geom = robot_geometry(measured)
        self.grid = None
        self.ex: Executor | None = None  # the plan executor (not rclpy's Node.executor)
        self.strategy = None
        self.others_plans: dict[str, Plan] = {}
        self.others_progress: dict[str, int] = {}
        self.others_state: dict[str, RobotState] = {}
        self.others_priority: dict[str, float] = {}
        self.others_round: dict[str, int] = {}
        self.plan_round = 0
        self._last_executing = -2
        self.orders: dict[str, object] = {}
        self.lift_q = 0.0
        self._published_plan_id = -1
        self._pending = 0
        self._nav_cache: tuple | None = None
        self._last_state_pub = 0.0
        self.step_err = 0.0
        self.step_yaw_err = 0.0
        self.pose = (0.0, 0.0, 0.0)
        self.last_err = 0.0
        self._lag_logged = 0.0
        self.status = "ACTIVE"          # ACTIVE | DEACTIVATING | INACTIVE | KILLED (operator commands)
        self.blocked_cells: list[int] = []
        self.coord_cpu = CpuMeter()     # CPU time in the coordination strategy (benchmarks: /metrics/coord)

        self.cmd_pub = self.create_publisher(Twist, f"/{self.name}/cmd_vel", 10)
        self.lift_pub = self.create_publisher(JointState, f"/{self.name}/lift_cmd", 10)
        self.state_pub = self.create_publisher(RobotState, "/fleet/state", 50)
        self.path_pub = self.create_publisher(PlanMsg, "/fleet/paths", PATHS_QOS)
        self.event_pub = self.create_publisher(OrderEvent, "/orders/events", 50)
        self.create_subscription(GridInfo, "/warehouse/grid", self._on_grid, latched_qos())
        self.create_subscription(Epoch, "/fleet/epoch", self._on_epoch, latched_qos())
        self.create_subscription(Odometry, f"/{self.name}/odom", self._on_odom, latest_qos())
        self.create_subscription(JointState, f"/{self.name}/joint_states", self._on_joints, latest_qos())
        self.create_subscription(PlanMsg, "/fleet/paths", self._on_path, QoSProfile(
            depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(RobotState, "/fleet/state", self._on_state, 100)
        self.create_subscription(OrderArray, "/orders", self._on_orders, latched_qos())
        self.cli_pickup = self.create_client(Pickup, "/scene/pickup")
        self.cli_release = self.create_client(Release, "/scene/release")
        self.cli_claim = self.create_client(ClaimOrder, "/orders/claim")
        self.params = {k: self.declare_parameter(k, v).value for k, v in (
            ("cbs_commit", 2), ("cbba_bundle", 2), ("comm_range", 0.0), ("tpts_cut", 2))}
        self.create_service(RobotCommand, f"/{self.name}/command", self._on_command)
        self.create_timer(0.25, self._tick)
        self.create_timer(0.2, self._publish_state)
        self.metrics_pub = self.create_publisher(String, "/metrics/coord", 10)
        self.create_timer(5.0, self._publish_metrics)
        self._epoch: Epoch | None = None

    def _publish_metrics(self) -> None:
        """Cumulative CPU time of the coordination strategy (sim-time timer; read by the manager)."""
        extra = getattr(self.strategy, "stats", None)
        self.metrics_pub.publish(String(data=json.dumps({
            "node": self.name, "cpu": round(self.coord_cpu.total, 6), "calls": self.coord_cpu.calls,
            "stats": extra if isinstance(extra, dict) else {}})))

    # ---- logging helpers for strategies
    def log_warn(self, msg: str) -> None:
        self.get_logger().warning(msg)

    def log_error(self, msg: str) -> None:
        self.get_logger().error(msg)

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def busy(self) -> bool:
        return self._pending > 0

    # ---- setup
    def _on_grid(self, m: GridInfo) -> None:
        if self.grid is not None:
            return
        self.grid, self.names, _ = msg_to_grid(m)
        k = self.names.index(self.name)
        self.home, self.offload = self.grid.homes[k], self.grid.offloads[k]
        self.private = set(self.grid.homes) | set(self.grid.offloads)
        self.private_others = self.private - {self.home, self.offload}
        self.rank = k
        self.ranks = {n: i for i, n in enumerate(self.names)}
        self.hnav = relaxed(self.grid)
        self.ex = Executor(self.name, self.grid, self.geom, self.home, State(self.home, E), self.batt,
                                 self.exec_cfg)
        self.strategy = strategies.make(self.algo, self)
        if self._epoch is not None:
            self.ex.set_epoch(self._epoch.t0)
        self.get_logger().info(f"{self.name}: home {self.grid.colrow(self.home)}, offload "
                               f"{self.grid.colrow(self.offload)}, algo {self.algo}, step {self.exec_cfg.step_time}s")

    def _on_epoch(self, m: Epoch) -> None:
        self._epoch = m
        if abs(m.step_time - self.exec_cfg.step_time) > 1e-9:
            self.get_logger().warning(f"epoch step {m.step_time}s != agent step {self.exec_cfg.step_time}s: using "
                                      "the epoch's")
            self.exec_cfg.step_time = m.step_time
        if self.ex is not None:
            self.ex.set_epoch(m.t0)

    # ---- inputs
    def _on_joints(self, m: JointState) -> None:
        if "lift_joint" in m.name:
            self.lift_q = m.position[list(m.name).index("lift_joint")]

    def _on_path(self, m: PlanMsg) -> None:
        if m.agent != self.name:
            self.others_plans[m.agent] = msg_to_plan(m)
            self.others_priority[m.agent] = float(m.priority)
            self.others_round[m.agent] = int(m.round)
            if self.strategy is not None:
                with self.coord_cpu:
                    self.strategy.on_path(m.agent)

    def _on_state(self, m: RobotState) -> None:
        if m.name != self.name:
            self.others_progress[m.name] = int(m.progress)
            self.others_state[m.name] = m

    def _on_orders(self, m: OrderArray) -> None:
        self.orders = {o.id: o for o in m.orders}

    # ---- control loop (every fresh odom message)
    def peers(self) -> dict[str, Peer]:
        out = {}
        for n in self.names:
            if n == self.name:
                continue
            st = self.others_state.get(n)
            p = self.others_plans.get(n)
            if st is None and p is None:
                out[n] = Peer(None, 0, -1, self.grid.homes[self.ranks[n]], self.ranks[n])
                continue
            progress = int(st.progress) if st is not None else p.t0
            fixed = tuple(int(c) for c in st.blocked_cells) if st is not None and st.status == "KILLED" else ()
            out[n] = Peer(p, progress, int(st.executing) if st is not None else -1,
                          int(st.cell) if st is not None else None, self.ranks[n], fixed)
        return out

    # ---- operator commands (/<name>/command, from the fleet monitor UI)
    @property
    def active(self) -> bool:
        return self.status == "ACTIVE"

    @property
    def killed(self) -> bool:
        return self.status == "KILLED"

    def killed_robots(self) -> set[str]:
        return {n for n, st in self.others_state.items() if st.status == "KILLED"}

    def dead_cells(self) -> frozenset[int]:
        """Cells blocked for good by killed robots (static obstacles)."""
        return frozenset(int(c) for st in self.others_state.values() if st.status == "KILLED"
                         for c in st.blocked_cells)

    def _on_command(self, req, resp):
        try:
            return self._command(req, resp)
        except Exception as e:  # noqa: BLE001  (a service callback must not take the agent down)
            import traceback
            traceback.print_exc()
            resp.ok, resp.message = False, f"internal error: {e!r}"
            return resp

    def _command(self, req, resp):
        cmd = req.command.strip().lower()
        ex = self.ex
        if ex is None or ex.epoch_t0 is None:
            resp.ok, resp.message = False, "not running yet"
        elif self.killed:
            resp.ok, resp.message = False, "the robot is out of service (killed)"
        elif cmd == "kill":
            self._kill()
            resp.ok, resp.message = True, f"killed; blocking cells {[self.grid.colrow(c) for c in self.blocked_cells]}"
        elif cmd == "deactivate":
            if ex.loaded_next:
                resp.ok, resp.message = False, "carrying a pallet: deliver it first"
            elif self.status in ("DEACTIVATING", "INACTIVE"):
                resp.ok, resp.message = True, f"already {self.status.lower()}"
            else:
                self._set_status("DEACTIVATING")
                resp.ok, resp.message = True, "going home to become inactive"
        elif cmd == "activate":
            if self.active:
                resp.ok, resp.message = True, "already active"
            else:
                self._set_status("ACTIVE")
                resp.ok, resp.message = True, "back to work"
        else:
            resp.ok, resp.message = False, f"unknown command {req.command!r}"
        if resp.ok:  # (one severity per logging call site: rclpy refuses to mix them)
            self.get_logger().info(f"command {cmd}: {resp.message}")
        else:
            self.get_logger().warning(f"command {cmd} refused: {resp.message}")
        return resp

    def _set_status(self, status: str) -> None:
        old, self.status = self.status, status
        if self.strategy is not None and old != status:
            with self.coord_cpu:
                self.strategy.on_status(old, status)
        self._publish_state(force=True)

    def _kill(self) -> None:
        ex = self.ex
        carried = ex.order_id if ex.loaded else ""
        fetching = ex.order_id if not ex.loaded and ex.order_id else ""
        ex.kill(self.k_now())
        self.blocked_cells = occupied_cells(self.grid, self.geom, self.pose, loaded=ex.loaded)
        self.cmd_pub.publish(Twist())
        if carried:
            self.publish_event(carried, "LOST")
        if fetching:
            self.publish_event(fetching, "UNASSIGNED")
        self._set_status("KILLED")
        self._publish_plan()
        self.get_logger().error(f"KILLED at {self.grid.colrow(ex.state.cell)}; blocking "
                                f"{[self.grid.colrow(c) for c in self.blocked_cells]}"
                                + (f"; pallet {carried} lost" if carried else ""))

    def _guard(self, k: int, fp) -> str | None:
        return blocker(k, fp, self.name, self.peers(), my_rank=self.rank)

    def _on_odom(self, m: Odometry) -> None:
        ex = self.ex
        if ex is None:
            return
        t = to_sec(m.header.stamp)
        p = m.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_of(p.orientation))
        out = ex.update(t, self.pose, self.lift_q, self._guard)
        tw = Twist()
        tw.linear.x, tw.angular.z = out.v, out.w
        self.cmd_pub.publish(tw)
        js = JointState()
        js.name, js.position = ["lift_joint"], [out.lift]
        self.lift_pub.publish(js)
        self.last_err = out.err_pos
        for ev in out.events:
            self._handle(ev, t)
        if ex.lag >= 0.5 and ex.lag > self._lag_logged + 0.5:
            a = ex.active
            self.get_logger().warning(
                f"lag {ex.lag:.1f} steps: executing {a.k if a else ex.progress} "
                f"{a.act.name if a else '-'} (started {t - a.t_start if a else 0:.2f}s ago), "
                f"blocked by {ex.blocked_by}")
        self._lag_logged = ex.lag if ex.lag > self._lag_logged + 0.5 or ex.lag < 0.5 else self._lag_logged
        if ex.plan_id != self._published_plan_id and ex.plan is not None:
            self._publish_plan()
        executing = ex.active.k if ex.active else -1
        if executing != self._last_executing:  # step starts matter to the other robots' guards: publish at once
            self._last_executing = executing
            if executing >= 0:
                self._publish_state(force=True)

    def _handle(self, ev, t: float) -> None:
        if ev.kind == "step_done":
            if not ev.data.get("chained"):  # chained moves hand over at speed: their error is not a step-end error
                self.step_err = max(self.step_err, ev.data["err"])
                self.step_yaw_err = max(self.step_yaw_err, math.degrees(ev.data["yaw_err"]))
            self._publish_state(force=True)
        elif ev.kind == "pickup":
            self._call(self.cli_pickup, Pickup.Request(robot=self.name, order_id=ev.data["order_id"]))
        elif ev.kind == "release":
            self._call(self.cli_release, Release.Request(robot=self.name))
        elif ev.kind == "picked":
            self.publish_event(ev.data["order_id"], "PICKED", ev.step)
        elif ev.kind == "released":
            self.publish_event(ev.data["order_id"], "DELIVERED", ev.step)
        elif ev.kind == "tracking":
            self.get_logger().warning(f"tracking at step {ev.step}: {ev.data}")
        elif ev.kind == "charged":
            self.get_logger().info(f"fully charged at home (step {ev.step})")
        if self.strategy is not None:
            with self.coord_cpu:
                self.strategy.on_event(ev)

    def _call(self, cli, req) -> None:
        if not cli.service_is_ready():
            self.ex.service_done(False, f"service {cli.srv_name} not available")
            return
        fut = cli.call_async(req)
        fut.add_done_callback(lambda f: self.ex.service_done(bool(f.result().ok), f.result().message)
                              if f.result() is not None else self.ex.service_done(False, "no response"))

    # ---- strategy support
    def _tick(self) -> None:
        if self.strategy is None or self.ex is None or self.ex.epoch_t0 is None or self.killed:
            return
        ex = self.ex
        if self.status == "DEACTIVATING" and ex.active is None and ex.state.cell == self.home \
                and (ex.plan is None or ex.progress >= ex.plan.t_end):
            self._set_status("INACTIVE")
        with self.coord_cpu:
            self.strategy.tick()

    def stand_cells(self) -> set[int]:
        return {o.cell for o in self.orders.values() if o.state in ("OPEN", "ASSIGNED")}

    def navigator(self, target: int | None = None) -> Navigator:
        """This robot's view: other robots' private cells and order stands (except ``target``) blocked; stands
        and all offload cells are stands (X-only, no turns)."""
        stands = frozenset(self.stand_cells() | set(self.grid.offloads))
        blocked = frozenset((self.private_others | self.stand_cells()) - ({target} if target is not None else set()))
        blocked |= self.dead_cells()
        key = (stands, blocked)
        if self._nav_cache is None or self._nav_cache[0] != key:
            self._nav_cache = (key, Navigator(self.grid, blocked, stands))
        return self._nav_cache[1]

    def k_now(self) -> int:
        return self.ex.step_at(self.now())

    def next_free_of(self, name: str) -> int:
        """First step another robot can still change (from its newest state)."""
        st = self.others_state.get(name)
        if st is None:
            p = self.others_plans.get(name)
            return p.t0 if p is not None else 0
        return int(st.executing) + 1 if st.executing >= 0 else int(st.progress)

    def start_point(self) -> tuple[int, State]:
        """(step, state) a plan computed now starts from (``Executor.plan_start``; adopt with ``wait_fill``)."""
        return self.ex.plan_start(self.k_now())

    def plan_of(self, name: str) -> Plan:
        p = self.others_plans.get(name)
        if p is None:
            p = Plan.stay(name, 0, State(self.grid.homes[self.ranks[name]], E))
        return p

    def reserve(self, res: ReservationTable, name: str, plan: Plan, commit_only: bool = False) -> None:
        """Add another robot's plan to ``res``: from its progress on, widened by its lag (``ReservationTable.add``).
        ``commit_only``: only the part it is committed to (until its next free step + 1), then its cell for two
        more steps (ADPP: a lower-priority robot gives way after that). A robot whose plan ends within that window
        is parked: it stays where it is (forever), as it has no reason to move."""
        st = self.others_state.get(name)
        progress = int(st.progress) if st is not None else plan.t0
        delay = max(0, self.k_now() + 1 - self.next_free_of(name))
        nf = self.next_free_of(name)
        if commit_only and plan.t_end > nf + 1:
            res.add(plan.truncated(nf + 1), delay, progress, park=2)
        else:
            res.add(plan, delay, progress)

    def reservations(self, plans: dict[str, Plan] | None = None, lower: set[str] = frozenset()) -> ReservationTable:
        """All other robots' plans (default: their published ones); robots in ``lower`` only with their committed
        part."""
        res = ReservationTable()
        for n in self.names:
            if n == self.name:
                continue
            p = plans.get(n) if plans is not None else None
            self.reserve(res, n, p if p is not None else self.plan_of(n), commit_only=n in lower)
        return res

    def trip_goals(self, cell: int) -> list[Goal]:
        return [Goal(cell, PICKUP_HEADINGS, Act.LIFT_UP), Goal(self.offload, frozenset({E}), Act.LIFT_DOWN),
                Goal(self.home, frozenset({E}))]

    def offload_goal(self) -> Goal:
        return Goal(self.offload, frozenset({E}), Act.LIFT_DOWN)

    def home_goals(self) -> list[Goal]:
        return [Goal(self.home, frozenset({E}))]

    def plan_goals(self, goals, res: ReservationTable, target: int | None = None, start=None,
                   max_steps: int = 500) -> Plan | None:
        """Space-time A* from ``start`` ((step, state); default ``start_point()``) through ``goals``."""
        t0, s0 = start if start is not None else self.start_point()
        t_start = time.monotonic()
        plan = plan_path(self.navigator(target), self.name, s0, t0, goals, res, max_steps=max_steps,
                         hnav=self.hnav)
        dt = time.monotonic() - t_start
        if dt > 0.5:
            self.get_logger().warning(f"planning took {dt:.2f}s")
        return plan

    def trip_estimate(self, s0: State, cell: int) -> int | None:
        """Lower bound of the steps here -> pickup at ``cell`` -> offload -> home (relaxed distances)."""
        hn = self.hnav
        best = None
        for h in PICKUP_HEADINGS:
            d1 = hn.distance(s0, cell, frozenset({h}))
            d2 = hn.distance(State(cell, h), self.offload, frozenset({E}))
            if d1 is not None and d2 is not None and (best is None or d1 + d2 < best):
                best = d1 + d2
        d3 = hn.distance(State(self.offload, E), self.home, frozenset({E}))
        return None if best is None or d3 is None else best + d3

    def affordable(self, plan: Plan, from_step: int | None = None) -> bool:
        """Does the battery cover ``plan`` (its moves and turns from ``from_step`` on) plus the reserve?"""
        k = 0 if from_step is None else max(0, from_step - plan.t0)
        # charge spent until the plan starts (the executing step) is not known exactly: one step of margin
        cost = self.batt.actions_cost(plan.actions[k:]) + self.batt.steps_cost(1)
        return self.ex.battery - cost >= self.batt.reserve

    def reservations_legacy(self) -> ReservationTable:
        res = ReservationTable()
        t_now = self.ex.next_free_step()
        for k, n in enumerate(self.names):
            if n == self.name:
                continue
            p = self.others_plans.get(n)
            res.add(p if p is not None else Plan.stay(n, t_now, State(self.grid.homes[k], E)))
        return res

    def ranking_navigator(self) -> Navigator:
        """One navigator for ranking all OPEN orders: only stands assigned to others are blocked, so its
        distances are lower bounds of the exact ones (fine for ranking and the battery estimate)."""
        taken = {o.cell for o in self.orders.values() if o.state == "ASSIGNED" and o.robot != self.name}
        stands = frozenset(self.stand_cells() | set(self.grid.offloads))
        blocked = frozenset(self.private_others | taken) | self.dead_cells()
        key = ("rank", stands, blocked)
        if getattr(self, "_rank_cache", None) is None or self._rank_cache[0] != key:
            self._rank_cache = (key, Navigator(self.grid, blocked, stands))
        return self._rank_cache[1]

    def best_affordable_order(self, s0: State) -> str | None:
        """Nearest OPEN order whose whole trip (here -> pickup -> offload -> home) the battery covers."""
        ex = self.ex
        nav = self.ranking_navigator()
        d3 = nav.distance(State(self.offload, E), self.home, frozenset({E}))
        best, best_d = None, None
        for o in self.orders.values():
            if o.state != "OPEN":
                continue
            d1 = nav.distance(s0, o.cell, PICKUP_HEADINGS)
            if d1 is None:
                continue
            d2 = min((d for h in PICKUP_HEADINGS if (d := nav.distance(State(o.cell, h), self.offload, frozenset({E})))
                      is not None), default=None)
            if not self.batt.can_afford(ex.battery, d1, d2, d3):
                continue
            if best_d is None or d1 < best_d:
                best, best_d = o.id, d1
        return best

    def plan_delivery(self, order_id: str) -> Plan | None:
        o = self.orders.get(order_id)
        if o is None:
            return None
        ex = self.ex
        t0 = ex.next_free_step()
        goals = [Goal(o.cell, PICKUP_HEADINGS, Act.LIFT_UP), Goal(self.offload, frozenset({E}), Act.LIFT_DOWN),
                 Goal(self.home, frozenset({E}))]
        return self._plan(goals, t0, target=o.cell)

    def plan_home(self) -> Plan | None:
        return self._plan([Goal(self.home, frozenset({E}))], self.ex.next_free_step())

    def _plan(self, goals, t0: int, target: int | None = None) -> Plan | None:
        ex = self.ex
        t_start = time.monotonic()
        plan = plan_path(self.navigator(target), self.name, ex.state_at(t0), t0, goals, self.reservations_legacy(),
                         max_steps=500, hnav=self.hnav)
        dt = time.monotonic() - t_start
        if dt > 0.5:
            self.get_logger().warning(f"planning took {dt:.2f}s")
        return plan

    def adopt(self, plan: Plan, purpose: str, order_id: str = "", round_: int | None = None,
              wait_fill: bool = False, quiet: bool = False) -> tuple[bool, str]:
        ok, msg = self.ex.adopt(plan, purpose, order_id, wait_fill=wait_fill)
        if ok:
            if round_ is not None:
                self.plan_round = int(round_)
            self._publish_plan()
        elif not quiet:
            self.get_logger().warning(f"adopt failed: {msg}")
        return ok, msg

    def generic_mode(self) -> str:
        ex = self.ex
        if ex.loaded:
            return "TO_OFFLOAD"
        if ex.order_id:
            return "TO_PICKUP"
        if ex.plan is not None and ex.progress < ex.plan.t_end:
            return "HOME" if ex.plan.states[-1].cell == self.home else ex.purpose
        return "IDLE"

    def claim(self, order_id: str, cb) -> None:
        if not self.cli_claim.service_is_ready():
            cb(False, "claim service not available")
            return
        self._pending += 1
        fut = self.cli_claim.call_async(ClaimOrder.Request(robot=self.name, order_id=order_id))

        def done(f):
            self._pending -= 1
            r = f.result()
            cb(bool(r.ok) if r else False, r.message if r else "no response")

        fut.add_done_callback(done)

    def publish_event(self, order_id: str, event: str, step: int | None = None) -> None:
        m = OrderEvent()
        m.stamp = stamp(self.now())
        m.order_id, m.robot, m.event = order_id, self.name, event
        m.step = int(step if step is not None else self.ex.progress)
        self.event_pub.publish(m)

    # ---- outputs
    def _publish_plan(self) -> None:
        ex = self.ex
        prio = float(self.strategy.priority) if self.strategy is not None else 0.0
        self.path_pub.publish(plan_to_msg(ex.plan, ex.plan_id, ex.order_id, ex.purpose, self.plan_round, prio))
        self._published_plan_id = ex.plan_id

    def _publish_state(self, force: bool = False) -> None:
        ex = self.ex
        if ex is None:
            return
        m = RobotState()
        m.stamp = stamp(self.now())
        m.name = self.name
        nxt = ex.active.end if ex.active else ex.state
        m.cell, m.heading = int(ex.state.cell), int(ex.state.h)
        m.progress = int(ex.progress)
        m.executing = int(ex.active.k) if ex.active else -1
        m.lag = float(ex.lag)
        m.battery = float(ex.battery)
        if self.status in ("KILLED", "INACTIVE"):
            m.mode = self.status
        else:
            m.mode = "BLOCKED" if ex.blocked_by else (self.strategy.mode if self.strategy else "IDLE")
        m.status = self.status
        m.blocked_cells = [int(c) for c in self.blocked_cells]
        m.order_id = ex.order_id
        m.loaded = bool(ex.loaded)
        m.plan_id = int(ex.plan_id)
        m.x, m.y, m.yaw = (float(v) for v in self.pose)
        m.tracking_error = float(self.last_err)
        m.step_error, m.step_yaw_error = float(self.step_err), float(self.step_yaw_err)
        m.message = f"blocked by {ex.blocked_by}" if ex.blocked_by else f"next cell {nxt.cell}"
        self.state_pub.publish(m)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RobotAgent()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:  # noqa: BLE001  callbacks racing the shutdown (e.g. publishing on a destroyed context)
        if rclpy.ok():
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl+C must not interrupt the cleanup
        try:
            node.cmd_pub.publish(Twist())
        except Exception:  # noqa: BLE001
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
