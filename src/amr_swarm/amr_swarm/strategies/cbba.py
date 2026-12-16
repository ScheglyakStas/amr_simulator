"""``cbba``: Consensus-Based Bundle Algorithm for the orders + Asynchronous Decentralized Prioritized Planning for the
paths, fully distributed: every robot runs this in its own agent process; there is no central node and no token.

**Task allocation: CBBA** (Choi, Brunet & How 2009; ``core.cbba``). Each robot bids for orders with the marginal gain
of inserting them into its bundle (at most ``cbba_bundle`` orders). The score of a bundle is the time-discounted
reward of its deliveries, R * lambda^(delivery step - spawn step), from the robot's position, via each pickup to
the robot's own offload stand (so robots whose offload lies near an order bid more for it). Bundles the battery
cannot cover (trip + way home + reserve, reachability rule) are not bid for. Robots broadcast their winning-bid
and winner lists on /cbba/bids; the consensus table resolves disagreements. With ``comm_range`` > 0 a robot only
hears robots within that distance (information spreads over several hops). A robot executes the first order of its
bundle; when it is about to pick it up the bid is frozen (raised beyond reach) so it is not lost at the last moment.

**Paths: ADPP** (Čáp, Novák, Kleiner & Selecký, "Prioritized planning algorithms for trajectory coordination of
multiple mobile robots", IEEE T-ASE 2015). Each robot plans its own path with space-time A*, avoiding the paths of
all robots with a higher priority (and only the committed next steps of the lower ones), and publishes it. When a
higher-priority robot publishes a path that collides with ours, we replan. Priority: carrying a pallet > on the
way to one > anything else; within a level, who entered it first; ties: lower robot index. A robot that finds no
path raises its priority above everyone (it then plans first and the others give way).
"""

from __future__ import annotations

import math

from amr_swarm_interfaces.msg import CbbaBids
from rclpy.qos import QoSProfile, ReliabilityPolicy

from ..core.actions import PICKUP_HEADINGS, State
from ..core.cbba import CBBA
from ..core.geometry import E
from ..ros_conv import stamp, to_sec
from .base import Strategy
from .tpts import pickup_step

REWARD = 100.0
LAMBDA = 0.99          # reward discount per step of delivery time
FREEZE_STEPS = 3       # freeze the bid this many steps before the pickup
FROZEN = 1e6
SETTLE = 0.75          # [s sim time] act on a new bundle head only once consensus kept it this long
BOOST = 1e7
BIDS_QOS = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)


class Cbba(Strategy):
    name = "cbba"

    def __init__(self, agent):
        super().__init__(agent)
        self.cb = CBBA(agent.name, agent.names, int(agent.params["cbba_bundle"]))
        self.range = float(agent.params["comm_range"])
        self.pub = agent.create_publisher(CbbaBids, "/cbba/bids", BIDS_QOS)
        agent.create_subscription(CbbaBids, "/cbba/bids", agent.coord_cpu.wrap(self._on_bids), BIDS_QOS)
        self.target: str | None = None       # order the current plan fetches
        self.goal: tuple = ("home",)         # what the current plan is for
        self.level = (0, 0)                  # (priority level, step it was entered)
        self.boost = 0.0
        self.failures = 0
        self.check_paths = True
        self.last_check = -1e9
        self.need_broadcast = True
        self.last_broadcast = -1e9
        self.announced: str | None = None    # order we reported ASSIGNED to the manager
        self.pending: tuple = ("home",)      # newest bundle head and since when (consensus settling)
        self.pending_since = 0.0
        self.banned: dict[str, float] = {}   # orders given up -> battery level that allows them again (charging)
        self.stats = {"replans_conflict": 0, "replans_goal": 0, "boosts": 0, "messages": 0}

    # ---- priority (ADPP)
    @property
    def priority(self) -> float:
        lvl, since = self.level
        return lvl * 1e6 - since + self.boost

    def _set_level(self, lvl: int) -> None:
        if self.level[0] != lvl:
            self.level = (lvl, self.agent.k_now())
            self.boost = 0.0
            self._priority_changed()

    def _priority_changed(self) -> None:
        """Others decide who gives way from the priority published with our path: republish it at once (stale
        priorities would let two robots both regard the other as the lower one)."""
        if self.agent.ex.plan is not None:
            self.agent._publish_plan()
            self.check_paths = True

    def higher(self, other: str) -> bool:
        a = self.agent
        mine = (self.priority, -a.rank)
        theirs = (a.others_priority.get(other, 0.0), -a.ranks[other])
        return theirs > mine

    # ---- CBBA scoring
    def _score(self, path: list[str]) -> float | None:
        a = self.agent
        if any(j in self.banned for j in path):
            return None
        hn = a.hnav
        t, s = a.start_point()
        steps = 0
        if a.ex.loaded_next:
            d = hn.distance(s, a.offload, frozenset({E}))
            if d is None:
                return None
            t, steps, s = t + d + 1, d, State(a.offload, E)
        total = 0.0
        for j in path:
            o = a.orders.get(j)
            if o is None:
                return None
            best = None
            for h in PICKUP_HEADINGS:
                d1 = hn.distance(s, o.cell, frozenset({h}))
                d2 = hn.distance(State(o.cell, h), a.offload, frozenset({E}))
                if d1 is not None and d2 is not None and (best is None or d1 + d2 < best):
                    best = d1 + d2
            if best is None:
                return None
            t += best + 2
            steps += best
            spawn = (o.t_spawn - a.ex.epoch_t0) / a.ex.T
            total += REWARD * LAMBDA ** max(0.0, t - spawn)
            s = State(a.offload, E)
        d3 = hn.distance(s, a.home, frozenset({E}))
        if d3 is None or not a.batt.can_afford(a.ex.battery, steps + d3):
            return None
        return total

    # ---- consensus transport
    def _on_bids(self, m: CbbaBids) -> None:
        a = self.agent
        if m.sender == a.name or a.ex is None:
            return
        if self.range > 0:
            st = a.others_state.get(m.sender)
            if st is None or math.hypot(st.x - a.pose[0], st.y - a.pose[1]) > self.range:
                return
        before = (dict(self.cb.y), dict(self.cb.z))
        yk = dict(zip(m.task_ids, m.bids))
        zk = dict(zip(m.task_ids, m.winners))
        sk = dict(zip(m.ts_agents, m.ts_times))
        self.cb.receive(m.sender, yk, zk, sk, to_sec(m.stamp))
        if (self.cb.y, self.cb.z) != before:
            self.need_broadcast = True  # relay what we learned (multi-hop consensus)

    def _broadcast(self) -> None:
        a = self.agent
        t = a.now()
        y, z, s = self.cb.message(t)
        m = CbbaBids()
        m.stamp = stamp(t)
        m.sender = a.name
        m.task_ids = sorted(self.cb.tasks)
        m.bids = [float(y.get(j, 0.0)) for j in m.task_ids]
        m.winners = [z.get(j, "") for j in m.task_ids]
        m.ts_agents = list(s)
        m.ts_times = [float(v) for v in s.values()]
        self.pub.publish(m)
        self.stats["messages"] += 1
        self.last_broadcast = t
        self.need_broadcast = False

    # ---- main loop
    def on_path(self, agent: str) -> None:
        self.check_paths = True

    def tick(self) -> None:
        a = self.agent
        ex = a.ex
        carried = ex.order_id if ex.loaded_next else None
        dead = a.dead_cells()
        tasks = {o.id for o in a.orders.values() if o.state in ("OPEN", "ASSIGNED") and o.id != carried
                 and o.cell not in dead}
        self.banned = {j: b for j, b in self.banned.items() if j in tasks and ex.battery < b}
        self.cb.set_tasks(tasks)
        killed = a.killed_robots()
        for j in list(self.cb.z):  # bids of killed robots are void (every robot resets them the same way)
            if self.cb.z.get(j) in killed:
                self.cb.y[j], self.cb.z[j] = 0.0, ""
        if not a.active:  # deactivating / inactive: no bids at all
            if self.cb.bundle:
                self.cb.release_all()
                self.need_broadcast = True
        elif self.cb.build_bundle(self._score):
            self.need_broadcast = True
        self._freeze()
        if self.need_broadcast or a.now() - self.last_broadcast > 1.0:
            self._broadcast()
        if a.busy():
            return
        # what should the robot be doing?
        if ex.loaded_next:
            goal = ("deliver", carried)
            self._set_level(2)
        elif not a.active:
            goal = ("home",)
            self._set_level(0)
        else:
            head = self.cb.path[0] if self.cb.path and self.cb.z.get(self.cb.path[0]) == a.name else None
            goal = ("fetch", head) if head else ("home",)
            if goal != self.pending:
                self.pending, self.pending_since = goal, a.now()
            if goal != self.goal and a.now() - self.pending_since < SETTLE:
                goal = self.goal if self.goal[0] in ("fetch", "home") else ("home",)  # let consensus settle
            self._set_level(1 if goal[0] == "fetch" else 0)
        stuck = bool(ex.blocked_by) and ex.lag >= 2.0
        if goal[0] == "deliver" and self.goal == ("fetch", goal[1]):
            self.goal = goal  # just picked it up: the plan already continues to the offload and home
        if goal != self.goal or not self._plan_complete(goal):
            self.stats["replans_goal"] += 1
            self._plan(goal)
        elif stuck:
            self.boost = max(self.boost, BOOST)
            self.stats["boosts"] += 1
            self._priority_changed()
            self._plan(goal)
        elif self.check_paths or a.now() - self.last_check > 2.0 * ex.T:
            self.check_paths = False
            self.last_check = a.now()
            if self._conflicts():
                self.stats["replans_conflict"] += 1
                self._plan(goal)
        self._announce()

    def _plan_complete(self, goal: tuple) -> bool:
        a = self.agent
        p = a.ex.plan
        if p is None:
            return goal == ("home",) and a.ex.state.cell == a.home
        if p.states[-1].cell != a.home:
            return False
        if goal[0] == "fetch":
            o = a.orders.get(goal[1])
            return o is not None and pickup_step(p, o.cell) is not None
        return True

    def _conflicts(self) -> bool:
        """Does our plan collide with a higher-priority path (or a lower one's committed steps)?"""
        a = self.agent
        p = a.ex.plan
        if p is None:
            return False
        lower = {n for n in a.names if n != a.name and not self.higher(n)}
        res = a.reservations(None, lower=lower)
        return res.conflict(p, t_from=a.ex.next_free_step()) is not None

    def _plan(self, goal: tuple) -> None:
        a = self.agent
        lower = {n for n in a.names if n != a.name and not self.higher(n)}
        res = a.reservations(None, lower=lower)
        target = None
        if goal[0] == "deliver":
            o = a.orders.get(goal[1])
            target = o.cell if o is not None and a.ex.state.cell == o.cell else None
            goals, purpose, oid = [a.offload_goal(), *a.home_goals()], "DELIVER", goal[1] or ""
        elif goal[0] == "fetch":
            o = a.orders.get(goal[1])
            if o is None:
                return
            target = o.cell
            goals, purpose, oid = a.trip_goals(o.cell), "DELIVER", goal[1]
        else:
            goals, purpose, oid = a.home_goals(), "HOME", ""
        plan = a.plan_goals(goals, res, target=target)
        if plan is not None and goal[0] == "fetch" and not a.affordable(plan):
            # the bid used lower-bound distances; the real path is too long for the battery: do not bid again
            # for this order until we have charged enough for this path
            a.log_warn(f"{goal[1]}: path of {len(plan.actions)} steps exceeds the battery ({a.ex.battery:.1f}%)")
            self.banned[goal[1]] = a.batt.actions_cost(plan.actions) + a.batt.steps_cost(1) + a.batt.reserve
            self.cb.drop(goal[1])
            self.need_broadcast = True
            return
        if plan is None:
            self.failures += 1
            if goal[0] == "fetch" and self.failures >= 3:
                a.log_warn(f"no path to {goal[1]} even with raised priority: giving it up")
                # again once fully charged (never, if it is full already)
                self.banned[goal[1]] = max(a.ex.battery + 1.0, a.batt.full)
                self.cb.drop(goal[1])
                self.failures = 0
                self.need_broadcast = True
            else:  # ADPP deadlock breaker: plan before everybody else next time
                self.boost = BOOST * (1 + self.failures)
                self.stats["boosts"] += 1
                self._priority_changed()
            return
        ok, msg = a.adopt(plan, purpose, oid, wait_fill=True, quiet=True)
        if ok:
            self.goal = goal
            self.target = goal[1] if goal[0] == "fetch" else None
            self.failures = 0
            self.check_paths = True

    def _freeze(self) -> None:
        """Lock the bid of the order we are about to pick up."""
        a = self.agent
        j = self.target
        if not j or self.cb.z.get(j) != a.name or self.cb.y.get(j, 0.0) >= FROZEN:
            return
        o = a.orders.get(j)
        p = a.ex.plan
        k = pickup_step(p, o.cell) if (o is not None and p is not None) else None
        if k is not None and k - a.k_now() <= FREEZE_STEPS:
            self.cb.y[j] += FROZEN
            self.need_broadcast = True

    def _announce(self) -> None:
        a = self.agent
        cur = self.target if not a.ex.loaded else None
        if cur == self.announced:
            return
        if self.announced:
            o = a.orders.get(self.announced)
            if o is not None and o.state == "ASSIGNED" and o.robot == a.name:
                a.publish_event(self.announced, "UNASSIGNED")
        if cur:
            a.publish_event(cur, "ASSIGNED")
        self.announced = cur

    def on_event(self, ev) -> None:
        a = self.agent
        if ev.kind == "picked":
            self.cb.set_tasks(self.cb.tasks - {ev.data.get("order_id")})
            self.target = None
            self.announced = None
        elif ev.kind == "pickup_failed":
            a.log_warn(f"pickup failed: {ev.data.get('message')}")
            j = ev.data.get("order_id")
            if j:
                self.cb.drop(j)
                self.need_broadcast = True
            self.goal = ("none",)
        elif ev.kind in ("released", "aborted"):
            self.goal = ("none",)
        elif ev.kind == "battery_empty":
            a.log_error("battery empty")
