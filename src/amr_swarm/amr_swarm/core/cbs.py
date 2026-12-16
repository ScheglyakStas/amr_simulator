"""Conflict-Based Search (Sharon et al. 2015) with bounded suboptimality, plus a prioritized fallback (pure Python).

The central planner (``--algo cbs``) plans all robots together. Each agent has a start state at step ``t0`` and a
goal sequence (pickup + LIFT_UP -> offload + LIFT_DOWN -> home, or just home); its low-level search is the space-time
A* of ``st_astar`` under the node's constraints, with the other agents' paths as a conflict-avoidance table (fewest
overlaps among equally short paths).

High level: a constraint tree. A node holds one path per agent; its first conflict (two footprints sharing a cell in
the same step, or a path crossing a parked agent) is split into two children that forbid the cell at that step to one
of the two agents. Nodes are chosen by a focal search: among open nodes with cost <= w * (lowest open cost), the one
with the fewest conflicts (w = 1: plain CBS, optimal for the sum of costs; w > 1: bounded suboptimal, much faster
on crowded instances). The search stops at a wall-clock budget; ``plan_fleet`` then falls back to prioritized
planning, and returns None if that fails too (the caller keeps the current plans).
"""

from __future__ import annotations

import heapq
import itertools
import time
from collections import defaultdict
from dataclasses import dataclass, field

from .actions import Navigator, State
from .plan import Conflict, Plan, find_conflicts
from .reservations import ReservationTable
from .st_astar import Goal, lower_bound, plan_path


class Infeasible(Exception):
    """An agent cannot reach its goals even alone (``agent``)."""

    def __init__(self, agent: str):
        super().__init__(f"{agent}: goals unreachable")
        self.agent = agent


@dataclass
class AgentTask:
    name: str
    nav: Navigator
    start: State
    goals: list[Goal]
    priority: float = 0.0      # prioritized fallback: higher plans first
    hnav: Navigator | None = None   # heuristic tables (default nav), see st_astar.plan_path


@dataclass
class Result:
    plans: dict[str, Plan]
    method: str                # cbs | prioritized
    cost: int
    lower_bound: int
    expanded: int = 0
    generated: int = 0
    seconds: float = 0.0
    note: str = ""


class ConflictTable:
    """Footprints of a set of paths (parked agents included) for counting overlaps."""

    def __init__(self, plans):
        self.at: dict[tuple[int, int], int] = defaultdict(int)
        self.park: dict[int, int] = {}
        for p in plans:
            for k, fp in enumerate(p.footprints):
                for c in fp:
                    self.at[(p.t0 + k, c)] += 1
            self.park[p.states[-1].cell] = p.t_end

    def count(self, cells, t: int) -> int:
        n = 0
        for c in cells:
            n += self.at.get((t, c), 0)
            pk = self.park.get(c)
            if pk is not None and t >= pk:
                n += 1
        return n


@dataclass
class _Node:
    constraints: dict[str, frozenset[tuple[int, int]]]
    paths: dict[str, Plan]
    cost: int
    conflicts: list[Conflict] = field(default_factory=list)


def _low_level(a: AgentTask, t0: int, constraints, fixed: list[Plan], others: list[Plan] | None, max_steps: int,
               max_expansions: int) -> Plan | None:
    res = ReservationTable()
    for p in fixed:
        res.add(p)
    for t, c in constraints:
        res.forbid(a.name, t, c)
    cat = ConflictTable(others) if others else None
    return plan_path(a.nav, a.name, a.start, t0, a.goals, res, max_steps=max_steps, max_expansions=max_expansions,
                     cat=cat, hnav=a.hnav)


def cbs(agents: list[AgentTask], t0: int, fixed: list[Plan] = (), w: float = 1.2, budget: float = 1.0,
        max_steps: int = 400, max_expansions: int = 60_000, initial: dict[str, Plan] | None = None) -> Result | None:
    """Conflict-free plans for all ``agents`` (avoiding the ``fixed`` plans), or None within ``budget`` seconds.
    Raises ``Infeasible`` if an agent cannot reach its goals at all (avoiding only the fixed plans).

    ``initial``: warm start. Root paths for agents whose goals have not changed since the last round (their
    current plans from ``t0`` on); the others get their shortest path that overlaps least with the paths already
    in the root. The search may still change every agent's path.
    """
    t_start = time.monotonic()
    fixed = list(fixed)
    initial = initial or {}
    lb = 0
    paths: dict[str, Plan] = {}
    for a in agents:
        if a.name in initial:
            paths[a.name] = initial[a.name]
    for a in agents:
        lb += lower_bound(a.nav, a.start, a.goals, a.hnav) or 0
        if a.name in paths:
            continue
        p = _low_level(a, t0, (), fixed, list(paths.values()), max_steps, max_expansions)
        if p is None:
            raise Infeasible(a.name)
        paths[a.name] = p
    paths = {a.name: paths[a.name] for a in agents}
    by_name = {a.name: a for a in agents}

    def conflicts(ps: dict[str, Plan]) -> list[Conflict]:
        return [c for c in find_conflicts(list(ps.values()) + fixed) if c.a in by_name or c.b in by_name]

    root = _Node({a.name: frozenset() for a in agents}, paths, sum(p.cost() for p in paths.values()))
    root.conflicts = conflicts(paths)
    tie = itertools.count()
    open_: list[tuple[int, int, _Node]] = [(root.cost, next(tie), root)]
    expanded = generated = 0
    while open_:
        if time.monotonic() - t_start > budget:
            return None
        c_min = open_[0][0]
        # focal: fewest conflicts among nodes within the bound (linear scan: the open list stays small)
        best_i = min((i for i, e in enumerate(open_) if e[0] <= w * c_min),
                     key=lambda i: (len(open_[i][2].conflicts), open_[i][0], open_[i][1]))
        _, _, node = open_[best_i]
        open_[best_i] = open_[-1]
        open_.pop()
        heapq.heapify(open_)
        expanded += 1
        if not node.conflicts:
            return Result(node.paths, "cbs", node.cost, lb, expanded, generated, time.monotonic() - t_start)
        cf = min(node.conflicts, key=lambda c: c.t)
        for who, t in ((cf.a, cf.t), (cf.b, cf.t - cf.lag)):
            if who not in by_name:
                continue  # a fixed plan: only the other agent can give way
            cons = dict(node.constraints)
            cons[who] = node.constraints[who] | {(t, cf.cells[0])}
            others = [p for n, p in node.paths.items() if n != who]
            p = _low_level(by_name[who], t0, cons[who], fixed, others, max_steps, max_expansions)
            if p is None:
                continue
            paths = dict(node.paths)
            paths[who] = p
            child = _Node(cons, paths, node.cost - node.paths[who].cost() + p.cost())
            child.conflicts = conflicts(paths)
            generated += 1
            heapq.heappush(open_, (child.cost, next(tie), child))
    return None


def prioritized(agents: list[AgentTask], t0: int, fixed: list[Plan] = (), budget: float = 2.0,
                max_steps: int = 400, max_expansions: int = 100_000) -> Result | None:
    """Plan agents one by one in priority order, each avoiding all earlier paths; an agent that finds no path is
    moved to the front and the round restarts (at most once per agent, within ``budget`` seconds). Until an agent
    is planned, the earlier ones keep out of its start cell for the first two steps, so that it can get away."""
    t_start = time.monotonic()
    order = sorted(agents, key=lambda a: -a.priority)
    tried_first: set[str] = set()
    while True:
        res = ReservationTable()
        for p in fixed:
            res.add(p)
        plans: dict[str, Plan] = {}
        failed = None
        for i, a in enumerate(order):
            for b in order[i + 1:]:
                res.forbid(a.name, t0, b.start.cell)
                res.forbid(a.name, t0 + 1, b.start.cell)
            p = plan_path(a.nav, a.name, a.start, t0, a.goals, res, max_steps=max_steps,
                          max_expansions=max_expansions, hnav=a.hnav)
            if p is None:
                failed = a
                break
            res.add(p)
            plans[a.name] = p
        if failed is None:
            cost = sum(p.cost() for p in plans.values())
            return Result(plans, "prioritized", cost, 0, seconds=time.monotonic() - t_start)
        if failed.name in tried_first or time.monotonic() - t_start > budget:
            return None
        tried_first.add(failed.name)
        order.remove(failed)
        order.insert(0, failed)


def plan_fleet(agents: list[AgentTask], t0: int, fixed: list[Plan] = (), w: float = 1.2, budget: float = 1.0,
               max_steps: int = 400, initial: dict[str, Plan] | None = None) -> Result | None:
    """CBS within ``budget``, else prioritized planning, else None."""
    t_start = time.monotonic()
    r = cbs(agents, t0, fixed, w, budget, max_steps, initial=initial)
    if r is not None:
        return r
    r = prioritized(agents, t0, fixed, budget=budget, max_steps=max_steps)
    if r is not None:
        r.seconds = time.monotonic() - t_start
        r.note = "cbs budget exceeded"
    return r
