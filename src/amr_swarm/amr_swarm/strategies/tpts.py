"""``tpts``: Token Passing with Task Swaps (Ma, Li, Kumar & Koenig, "Lifelong multi-agent path finding for online
pickup and delivery tasks", AAMAS 2017), distributed over ROS: every robot runs this in its own agent process.

**The token** (TptsToken on /tpts/token, broadcast to all, only the holder changes it) carries the open tasks
(orders not picked yet) with their assignee and the assignee's pickup step, every robot's current path and the queue
of robots that asked for it (/tpts/request). Whoever holds it plans against exactly the paths in it, so the paths
stay conflict-free without any central node; then it passes the token to the next robot in the queue.

**A free robot** (not carrying a pallet, no task) asks for the token when there is a task it could take. Holding it,
it goes through the tasks nearest first. It takes a task that is unassigned, or that it would reach earlier than
the robot it is assigned to (a **swap**), if it finds a path pickup -> its offload -> home that its battery covers
(reachability rule). After a swap the other robot's path is cut a few steps ahead (``tpts_cut``: its committed
steps) and it gets the token next, to look for another task. With no task the robot goes home (it parks and
charges there; homes are private, so parked robots never block anyone).

Robots carrying a pallet or on their way to one do not ask for the token, unless their plan broke (failed
pickup) or they are stuck. Robots only change their path while holding the token; the one exception is the victim
of a swap, which adopts the cut-down path the moment it sees the token.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from amr_swarm_interfaces.msg import TptsToken
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from ..core.actions import PICKUP_HEADINGS, Act
from ..core.plan import Plan
from ..ros_conv import msg_to_plan, plan_to_msg
from .base import Strategy

TOKEN_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
REQUEST_QOS = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)


@dataclass
class Task:
    cell: int
    agent: str = ""
    arrival: int = -1


@dataclass
class Token:
    version: int
    holder: str
    queue: list[str] = field(default_factory=list)
    tasks: dict[str, Task] = field(default_factory=dict)
    paths: dict[str, Plan] = field(default_factory=dict)


def token_to_msg(tok: Token) -> TptsToken:
    m = TptsToken()
    m.version, m.holder, m.queue = int(tok.version), tok.holder, list(tok.queue)
    for tid, t in tok.tasks.items():
        m.task_ids.append(tid)
        m.task_cells.append(int(t.cell))
        m.task_agents.append(t.agent)
        m.task_arrival.append(int(t.arrival))
    m.paths = [plan_to_msg(p, 0, "", "", tok.version) for p in tok.paths.values()]
    return m


def msg_to_token(m: TptsToken) -> Token:
    tasks = {tid: Task(int(c), a, int(t)) for tid, c, a, t in zip(m.task_ids, m.task_cells, m.task_agents,
                                                                    m.task_arrival)}
    return Token(int(m.version), m.holder, list(m.queue), tasks, {p.agent: msg_to_plan(p) for p in m.paths})


def pickup_step(plan: Plan, cell: int) -> int | None:
    for k, a in enumerate(plan.actions):
        if a == Act.LIFT_UP and plan.states[k].cell == cell:
            return plan.t0 + k
    return None


class Tpts(Strategy):
    name = "tpts"

    def __init__(self, agent):
        super().__init__(agent)
        self.token: Token | None = None
        self.seen = 0
        self.last_request = -1e9
        self.backoff_until = 0.0
        self.last_token_time = agent.now()
        self.requests_seen: dict[str, float] = {}
        self.cut = int(agent.params["tpts_cut"])
        self.token_pub = agent.create_publisher(TptsToken, "/tpts/token", TOKEN_QOS)
        self.request_pub = agent.create_publisher(String, "/tpts/request", REQUEST_QOS)
        agent.create_subscription(TptsToken, "/tpts/token", agent.coord_cpu.wrap(self._on_token), TOKEN_QOS)
        agent.create_subscription(String, "/tpts/request", agent.coord_cpu.wrap(self._on_request), REQUEST_QOS)
        self.stats = {"held": 0, "swaps": 0, "taken": 0}

    # ---- token transport
    @property
    def holding(self) -> bool:
        return self.token is not None and self.token.holder == self.agent.name

    def _on_token(self, m: TptsToken) -> None:
        if m.version <= self.seen:
            return
        self.seen = m.version
        self.token = msg_to_token(m)
        self.last_token_time = self.agent.now()
        if self.agent.ex is None:
            return
        if self.agent.killed:
            if self.holding:  # out of service: hand the token on at once
                self._release_self()
                self._pass()
            return
        self._sync_self()
        if self.holding:
            self._work()

    def _on_request(self, m: String) -> None:
        self.requests_seen[m.data] = self.agent.now()
        if self.holding and m.data != self.agent.name and m.data not in self.token.queue:
            self.token.queue.append(m.data)
            self._pass()

    def _publish(self) -> None:
        self.token.version = max(self.token.version, self.seen) + 1
        self.seen = self.token.version
        self.token_pub.publish(token_to_msg(self.token))
        self.last_token_time = self.agent.now()

    def _pass(self) -> None:
        tok, me = self.token, self.agent.name
        dead = self.agent.killed_robots()
        tok.queue = [q for i, q in enumerate(tok.queue) if q != me and q not in tok.queue[:i] and q not in dead]
        tok.holder = tok.queue.pop(0) if tok.queue else me
        self._publish()

    # ---- helpers
    def _live(self, tid: str) -> bool:
        """Is the order still waiting to be picked (the token may lag behind /orders)?"""
        o = self.agent.orders.get(tid)
        return o is None or o.state in ("OPEN", "ASSIGNED")

    def _my_task(self) -> str | None:
        if self.token is None:
            return None
        return next((tid for tid, t in self.token.tasks.items() if t.agent == self.agent.name and self._live(tid)),
                    None)

    def _sync_self(self) -> None:
        """A swap cut our path in the token: follow it (stop where it ends) right away."""
        a = self.agent
        tp = self.token.paths.get(a.name)
        p = a.ex.plan
        if tp is None or p is None or tp.t0 != p.t0 or len(tp.actions) >= len(p.actions) \
                or p.actions[:len(tp.actions)] != tp.actions:
            return
        ok, msg = a.adopt(Plan.stay(a.name, tp.t_end, tp.states[-1]), "PARK", "", quiet=True)
        if ok:
            a.log_warn(f"task taken over by another robot: stopping at step {tp.t_end}")
        else:
            a.log_warn(f"swap cut my path at step {tp.t_end} but I am past it ({msg})")
        self.backoff_until = 0.0
        self._request(force=True)

    def _request(self, force: bool = False) -> None:
        a = self.agent
        now = a.now()
        if self.holding or (not force and now - self.last_request < 0.5 * a.ex.T):
            return
        self.last_request = now
        self.request_pub.publish(String(data=a.name))

    def _plan_complete(self, plan: Plan | None) -> bool:
        """Does our plan still lead to where it should (home, after the current task if any)?"""
        a = self.agent
        if plan is None:
            return a.ex.state.cell == a.home
        if plan.states[-1].cell != a.home:
            return False
        tid = self._my_task()
        if tid is not None and not a.ex.loaded_next:
            return pickup_step(plan, self.token.tasks[tid].cell) is not None
        if a.ex.loaded_next:
            return any(act == Act.LIFT_DOWN for act in plan.actions[max(0, a.ex.progress - plan.t0):])
        return True

    def _wants_task(self) -> bool:
        """Is there a task this (free) robot could take or win in a swap (lower bound check)?"""
        a = self.agent
        tasks = {tid: t for tid, t in self.token.tasks.items() if self._live(tid)} if self.token else {}
        for o in a.orders.values():
            if o.state == "OPEN" and o.id not in tasks:
                tasks[o.id] = Task(o.cell)
        if not tasks:
            return False
        t0, s0 = a.start_point()
        for t in tasks.values():
            est = a.trip_estimate(s0, t.cell)
            if est is None or not a.batt.can_afford(a.ex.battery, est):
                continue
            if not t.agent:
                return True
            d1 = min((d for h in PICKUP_HEADINGS if (d := a.hnav.distance(s0, t.cell, frozenset({h}))) is not None),
                     default=None)
            if d1 is not None and t0 + d1 < t.arrival and t.arrival > a.next_free_of(t.agent) + self.cut + 1:
                return True
        return False

    # ---- main loop
    def tick(self) -> None:
        a = self.agent
        now = a.now()
        if self.token is None:
            if a.rank == 0 and now >= a.ex.epoch_t0 - a.ex.T:  # the first robot creates the token
                self.token = Token(0, a.name, [], {}, {n: (a.ex.plan if n == a.name and a.ex.plan else a.plan_of(n))
                                                      for n in a.names})
                self._publish()
                self._work()
            return
        if self.holding:
            if self.token.queue:
                self._pass()
            elif self._needs_work():
                self._work()
            return
        if self._needs_work():
            self._request()
        if a.rank == 0 and now - self.last_token_time > 20 * a.ex.T and any(
                t > self.last_token_time for t in self.requests_seen.values()):
            a.log_warn("token lost: regenerating it")
            self.token.holder = a.name
            self.token.version += 1000
            self._work()

    def _needs_work(self) -> bool:
        a = self.agent
        ex = a.ex
        if a.busy() or a.now() < self.backoff_until and not ex.blocked_by:
            return False
        if ex.lag >= 2.0 and ex.blocked_by:
            return True  # stuck behind an inconsistency: replan
        plan = ex.plan
        if not a.active and not ex.loaded_next:  # deactivating / inactive: only the way home
            return self._my_task() is not None or not self._home_only(plan)
        if not self._plan_complete(plan):
            return True
        if ex.loaded_next or self._my_task() is not None:
            return False
        return self._wants_task()

    def _home_only(self, plan) -> bool:
        """Does the plan just lead home (no pickup ahead)?"""
        a = self.agent
        if plan is None:
            return a.ex.state.cell == a.home
        rest = plan.actions[max(0, a.ex.progress - plan.t0):]
        return plan.states[-1].cell == a.home and Act.LIFT_UP not in rest

    def _release_self(self) -> None:
        """Our tasks back to the pool, our path in the token = what we actually do now."""
        a = self.agent
        for t in self.token.tasks.values():
            if t.agent == a.name:
                t.agent, t.arrival = "", -1
        if a.ex.plan is not None:
            self.token.paths[a.name] = a.ex.plan

    def on_status(self, old: str, new: str) -> None:
        a = self.agent
        if new == "KILLED":
            if self.holding:
                self._release_self()
                self._pass()
        elif new == "DEACTIVATING":
            self.backoff_until = 0.0
            self._request(force=True)
        elif new == "ACTIVE":
            self.backoff_until = 0.0
        a.get_logger().info(f"tpts: {old} -> {new}")

    def _work(self) -> None:
        """Holding the token: bring it up to date, plan for ourselves, pass it on."""
        a = self.agent
        tok, me = self.token, a.name
        self.stats["held"] += 1
        if a.ex.plan is not None:
            tok.paths[me] = a.ex.plan
        # killed robots: their path is a stay where they stopped, their tasks go back to the pool
        dead_cells = a.dead_cells()
        for x in a.killed_robots():
            tok.paths[x] = a.plan_of(x)
            for t in tok.tasks.values():
                if t.agent == x:
                    t.agent, t.arrival = "", -1
        for tid in [tid for tid, t in tok.tasks.items() if t.cell in dead_cells]:
            del tok.tasks[tid]
        # tasks: add new orders, drop picked / vanished ones, free tasks whose robot no longer plans to fetch them
        for o in a.orders.values():
            if o.state == "OPEN" and o.id not in tok.tasks and o.cell not in dead_cells:
                tok.tasks[o.id] = Task(int(o.cell))
        for tid in list(tok.tasks):
            o = a.orders.get(tid)
            if o is not None and o.state not in ("OPEN", "ASSIGNED"):
                del tok.tasks[tid]
                continue
            t = tok.tasks[tid]
            if t.agent and (t.agent not in tok.paths or pickup_step(tok.paths[t.agent], t.cell) is None):
                t.agent, t.arrival = "", -1
        stuck = bool(a.ex.blocked_by) and a.ex.lag >= 2.0
        tid = self._my_task()
        if not a.active and not a.ex.loaded_next:  # deactivating / inactive: drop the task, go home
            if tid is not None:
                tok.tasks[tid].agent, tok.tasks[tid].arrival = "", -1
                a.publish_event(tid, "UNASSIGNED")
            if tid is not None or stuck or not self._home_only(a.ex.plan):
                self._replan(a.home_goals(), "HOME", "")
        elif a.ex.loaded_next:
            if stuck or not self._plan_complete(a.ex.plan):
                self._replan([a.offload_goal(), *a.home_goals()], "DELIVER", a.ex.order_id)
        elif tid is not None and self._plan_complete(a.ex.plan):
            if stuck:
                self._get_task(only=tid)
        else:  # free, or our task's plan broke (failed pickup): (re)take a task, else go home
            if tid is not None:
                tok.tasks[tid].agent, tok.tasks[tid].arrival = "", -1
            if not self._get_task():
                if stuck or not self._plan_complete(a.ex.plan):
                    self._replan(a.home_goals(), "HOME", "")
                self.backoff_until = a.now() + 2 * a.ex.T
        tok.paths[me] = a.ex.plan if a.ex.plan is not None else tok.paths.get(me)
        self._pass()

    def _replan(self, goals, purpose: str, order_id: str, target: int | None = None) -> bool:
        a = self.agent
        for _ in range(2):
            start = a.start_point()
            res = a.reservations(self.token.paths)
            plan = a.plan_goals(goals, res, target=target, start=start)
            if plan is None:
                a.log_warn(f"no path for {purpose}")
                return False
            ok, _ = a.adopt(plan, purpose, order_id, round_=self.token.version, wait_fill=True, quiet=True)
            if ok:
                return True
        return False

    def _get_task(self, only: str | None = None) -> bool:
        """TPTS GetTask for this robot: nearest task first, take it if unassigned or if we get there earlier."""
        a = self.agent
        tok, me = self.token, a.name
        t0, s0 = a.start_point()
        cands = []
        for tid, t in tok.tasks.items():
            if only is not None and tid != only:
                continue
            if t.agent and t.agent != me and t.arrival <= a.next_free_of(t.agent) + self.cut + 1:
                continue  # too late to take it over
            est = a.trip_estimate(s0, t.cell)
            if est is None or not a.batt.can_afford(a.ex.battery, est):
                continue
            d1 = min((d for h in PICKUP_HEADINGS if (d := a.hnav.distance(s0, t.cell, frozenset({h}))) is not None),
                     default=None)
            if d1 is None or (t.agent and t.agent != me and t0 + d1 >= t.arrival):
                continue
            cands.append((d1, tid))
        for _, tid in sorted(cands):
            t = tok.tasks[tid]
            victim = t.agent if t.agent and t.agent != me else None
            paths = dict(tok.paths)
            cut_at = None
            if victim:
                cut_at = a.next_free_of(victim) + self.cut
                paths[victim] = paths[victim].truncated(cut_at)
            for _ in range(2):
                start = a.start_point()
                plan = a.plan_goals(a.trip_goals(t.cell), a.reservations(paths), target=t.cell, start=start)
                if plan is None or not a.affordable(plan):
                    plan = None
                    break
                arrival = pickup_step(plan, t.cell)
                if victim and arrival >= t.arrival:
                    plan = None
                    break
                ok, _ = a.adopt(plan, "DELIVER", tid, round_=tok.version, wait_fill=True, quiet=True)
                if ok:
                    break
                plan = None
            if plan is None:
                continue
            old_arrival = t.arrival
            t.agent, t.arrival = me, arrival
            self.stats["taken"] += 1
            if victim:
                self.stats["swaps"] += 1
                tok.paths[victim] = paths[victim]
                tok.queue = [victim] + [q for q in tok.queue if q != victim]
                a.get_logger().info(f"swap: took {tid} from {victim} (pickup at step {arrival} instead of {old_arrival}, its path cut at {cut_at})")
            a.publish_event(tid, "ASSIGNED")
            return True
        return False

    def on_event(self, ev) -> None:
        a = self.agent
        if ev.kind == "pickup_failed":
            a.log_warn(f"pickup failed: {ev.data.get('message')}")
            if ev.data.get("order_id"):
                a.publish_event(ev.data["order_id"], "UNASSIGNED")
            self._request(force=True)
        elif ev.kind in ("aborted", "released"):
            self.backoff_until = 0.0
        elif ev.kind == "battery_empty":
            a.log_error("battery empty")

