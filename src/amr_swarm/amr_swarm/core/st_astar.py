"""Space-time A* for one agent over (cell, heading, goal stage, time) (pure Python).

The agent visits ``goals`` in order. A goal is a cell, optionally a set of allowed headings, and optionally an action
performed there on arrival (``LIFT_UP`` / ``LIFT_DOWN``, one step). The plan ends at the last goal, where the agent
must be able to stay forever (``hold``, unless ``hold=False``); if it cannot hold it yet, the plan may step aside and
come back. Every step's footprint must be free in the reservation table
(other agents' plans, parks and CBS constraints).

Time is collapsed once the reservation table becomes static for this agent (``static_after``): from then on the
search is a plain shortest-path search, which keeps it finite when the goal is unreachable.

The heuristic is exact for a single agent on the static grid: the reverse-BFS distance to the current goal plus
lower bounds for the remaining legs and goal actions.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass

from .actions import Act, Navigator, State
from .plan import Plan
from .reservations import ReservationTable


@dataclass(frozen=True)
class Goal:
    cell: int
    headings: frozenset[int] | None = None
    action: Act | None = None

    def reached(self, s: State) -> bool:
        return s.cell == self.cell and (self.headings is None or s.h in self.headings)


@dataclass
class SearchStats:
    expanded: int = 0
    generated: int = 0


def _rest_bounds(nav: Navigator, goals: list[Goal]) -> list[int] | None:
    """rest[i]: lower bound on the steps needed after reaching goal i (legs i -> i+1 -> ... plus goal actions)."""
    n = len(goals)
    rest = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        g = goals[i]
        step = 1 if g.action is not None else 0
        if i + 1 < n:
            nxt = goals[i + 1]
            hs = range(4) if g.headings is None else g.headings
            legs = [nav.distance(State(g.cell, h), nxt.cell, nxt.headings) for h in hs]
            legs = [d for d in legs if d is not None]
            if not legs:
                return None
            step += min(legs)
        rest[i] = step + rest[i + 1]
    return rest


def lower_bound(nav: Navigator, start: State, goals: list[Goal], hnav: Navigator | None = None) -> int | None:
    """The A* heuristic at the start: a lower bound on the plan's length (None = goals unreachable)."""
    hn = hnav if hnav is not None else nav
    if not goals:
        return 0
    rest = _rest_bounds(hn, goals)
    d = hn.distance(start, goals[0].cell, goals[0].headings)
    return None if rest is None or d is None else d + rest[0]


def plan_path(nav: Navigator, agent: str, start: State, t0: int, goals: list[Goal],
              res: ReservationTable | None = None, *, hold: bool = True, max_steps: int = 600,
              max_expansions: int = 200_000, stats: SearchStats | None = None, cat=None,
              hnav: Navigator | None = None) -> Plan | None:
    """Shortest plan visiting ``goals`` from ``start`` at step ``t0`` that keeps out of ``res``.

    ``cat``: optional conflict-avoidance table (``count(cells, t) -> int``, e.g. the other agents' paths in a CBS
    node): among equally short plans the one with the fewest footprint overlaps with it is returned.
    ``hnav``: navigator for the heuristic tables (default ``nav``). A less restricted one (e.g. without stands and
    private cells, see ``relaxed``) keeps the heuristic admissible and its tables valid for the whole run.
    """
    res = res if res is not None else ReservationTable()
    stats = stats if stats is not None else SearchStats()
    n_goals = len(goals)
    hn = hnav if hnav is not None else nav
    rest = _rest_bounds(hn, goals) if goals else [0]
    if rest is None:
        return None
    tables = [hn.distances_to(g.cell, g.headings) for g in goals]
    t_static = res.static_after(agent)

    def h(s: State, stage: int) -> int | None:
        if stage == n_goals:
            # all goals visited: the plan must still end at the last goal (it may step aside and come back)
            return tables[-1].get(s) if n_goals else 0
        d = tables[stage].get(s)
        if d is None:
            return None
        return d + rest[stage]

    h0 = h(start, 0)
    if h0 is None:
        return None
    tie = itertools.count()
    start_key = (start, 0, min(t0, t_static))
    # node: (f, conflicts, -g, tie, state, stage, t)
    open_ = [(h0, 0, 0, next(tie), start, 0, t0)]
    parent: dict[tuple, tuple | None] = {start_key: None}
    g_best: dict[tuple, tuple[int, int]] = {start_key: (0, 0)}
    big = (1 << 30, 0)

    def push(s: State, stage: int, t: int, prev_key: tuple, act: Act | None, conf: int, fp) -> None:
        hh = h(s, stage)
        if hh is None or t - t0 > max_steps:
            return
        key = (s, stage, min(t, t_static))
        g = t - t0
        if cat is not None and fp:
            conf += cat.count(fp, t - 1)
        if g_best.get(key, big) <= (g, conf):
            return
        g_best[key] = (g, conf)
        parent[key] = (prev_key, act, t)
        stats.generated += 1
        heapq.heappush(open_, (g + hh, conf, -g, next(tie), s, stage, t))

    while open_:
        _, conf, neg_g, _, s, stage, t = heapq.heappop(open_)
        key = (s, stage, min(t, t_static))
        if g_best.get(key) != (-neg_g, conf):
            continue  # stale entry
        stats.expanded += 1
        if stats.expanded > max_expansions:
            return None
        if stage == n_goals and (not n_goals or goals[-1].reached(s)) and (not hold or res.can_hold(s.cell, t, agent)):
            return _reconstruct(nav, agent, t0, start, key, parent)
        if stage < n_goals and goals[stage].reached(s):
            g = goals[stage]
            if g.action is None:
                push(s, stage + 1, t, key, None, conf, None)
            elif res.free((s.cell,), t, agent):
                push(s, stage + 1, t + 1, key, g.action, conf, (s.cell,))
        if res.free((s.cell,), t, agent):
            push(s, stage, t + 1, key, Act.WAIT, conf, (s.cell,))
        for act, n in nav.successors(s):
            fp = nav.footprint(s, act)
            if res.free(fp, t, agent):
                push(n, stage, t + 1, key, act, conf, fp)
    return None


def _reconstruct(nav: Navigator, agent: str, t0: int, start: State, key: tuple, parent: dict) -> Plan:
    acts: list[Act] = []
    while parent[key] is not None:
        prev, act, _ = parent[key]
        if act is not None:
            acts.append(act)
        key = prev
    acts.reverse()
    return Plan.from_actions(nav, agent, t0, start, acts)
