"""Space-time reservation table: which agent holds which cell during which step (pure Python).

Used by prioritized planning (TPTS, ADPP) as the set of higher-priority paths, and by the CBS low level for its
constraints (``forbid``). A plan reserves its footprint for every step and its final cell **forever** from its end
on (the robot parks there), so a later plan may only end ("hold") in a cell that nobody needs any more.
"""

from __future__ import annotations

from collections import defaultdict

from .actions import Act
from .plan import Plan


class ReservationTable:
    def __init__(self, k_robust: int = 0):
        self.k_robust = k_robust
        self._at: dict[tuple[int, int], str] = {}                    # (t, cell) -> agent
        self._last: dict[int, dict[str, int]] = defaultdict(dict)    # cell -> agent -> last step it is used
        self._park: dict[int, tuple[int, str]] = {}                  # cell -> (from t, agent), held forever
        self._plans: dict[str, Plan] = {}
        self._delay: dict[str, int] = {}
        self._forbid: dict[str, set[tuple[int, int]]] = defaultdict(set)  # agent -> {(t, cell)} (CBS constraints)
        self.horizon = 0
        """Last step with a time-bounded reservation; after it the world only changes through parks."""

    # ---- content
    def add(self, plan: Plan, delay: int = 0, from_step: int | None = None, park: bool | int = True) -> None:
        """Reserve ``plan``'s footprints and its end cell (forever, from ``t_end``).

        ``from_step``: steps before it are already executed and not reserved. ``delay``: the robot runs up to this
        many steps behind its plan, so each footprint is held from its step to ``delay`` steps later (any timing in
        between is then conflict-free). ``park``: True = the end cell is held forever; an int n = only for n more
        steps (an agent expected to move on, e.g. a lower-priority one in ADPP).
        """
        if park is not True:
            end = plan.states[-1]
            ext = [Act.WAIT] * int(park)
            plan = Plan(plan.agent, plan.t0, plan.states + [end] * len(ext), plan.actions + ext,
                        plan.footprints + [(end.cell,)] * len(ext))
        if plan.agent in self._plans:
            self.remove(plan.agent)
        self._plans[plan.agent] = plan
        self._delay[plan.agent] = delay
        k0 = 0 if from_step is None else max(0, min(from_step - plan.t0, len(plan.footprints)))
        for k in range(k0, len(plan.footprints)):
            t = plan.t0 + k
            for c in plan.footprints[k]:
                for d in range(delay + 1):
                    self._at[(t + d, c)] = plan.agent
                last = self._last[c]
                last[plan.agent] = max(last.get(plan.agent, t + delay), t + delay)
            self.horizon = max(self.horizon, t + delay)
        if park is True:
            end = plan.states[-1].cell
            self._park[end] = (plan.t_end, plan.agent)
        self.horizon = max(self.horizon, plan.t_end)

    def remove(self, agent: str) -> None:
        plan = self._plans.pop(agent, None)
        if plan is None:
            return
        delay = self._delay.pop(agent, 0)
        for k, fp in enumerate(plan.footprints):
            t = plan.t0 + k
            for c in fp:
                for d in range(delay + 1):
                    if self._at.get((t + d, c)) == agent:
                        del self._at[(t + d, c)]
                self._last[c].pop(agent, None)
        end = plan.states[-1].cell
        if self._park.get(end, (0, None))[1] == agent:
            del self._park[end]

    def conflict(self, plan: Plan, t_from: int | None = None) -> tuple[int, str] | None:
        """First (step, other agent) where ``plan`` (from ``t_from`` on) collides with the table, else None;
        its end cell must stay holdable forever."""
        k0 = 0 if t_from is None else max(0, t_from - plan.t0)
        for k in range(k0, len(plan.footprints)):
            t = plan.t0 + k
            for c in plan.footprints[k]:
                who = self.holder(t, c, plan.agent)
                if who is not None:
                    return t, who
        end = plan.states[-1].cell
        if not self.can_hold(end, plan.t_end, plan.agent):
            pk = self._park.get(end)
            who = pk[1] if pk is not None and pk[1] != plan.agent else next(
                (a for a, last in self._last.get(end, {}).items() if a != plan.agent and last >= plan.t_end), "?")
            return plan.t_end, who
        return None

    def plans(self) -> list[Plan]:
        return list(self._plans.values())

    def forbid(self, agent: str, t: int, cell: int) -> None:
        self._forbid[agent].add((t, cell))
        self.horizon = max(self.horizon, t)

    # ---- queries
    def holder(self, t: int, cell: int, agent: str) -> str | None:
        """Another agent holding ``cell`` during step ``t`` or within ``k_robust`` steps of it, else None."""
        fb = self._forbid.get(agent)
        if fb and (t, cell) in fb:
            return "<constraint>"
        k = self.k_robust
        if k == 0:
            a = self._at.get((t, cell))
            if a is not None and a != agent:
                return a
        else:
            for dt in range(-k, k + 1):
                a = self._at.get((t + dt, cell))
                if a is not None and a != agent:
                    return a
        pk = self._park.get(cell)
        if pk is not None and pk[1] != agent and t + k >= pk[0]:
            return pk[1]
        return None

    def free(self, cells, t: int, agent: str) -> bool:
        for c in cells:
            if self.holder(t, c, agent) is not None:
                return False
        return True

    def can_hold(self, cell: int, t: int, agent: str) -> bool:
        """May ``agent`` stay in ``cell`` from step ``t`` on, forever?"""
        pk = self._park.get(cell)
        if pk is not None and pk[1] != agent:
            return False
        if any(a != agent and last >= t - self.k_robust for a, last in self._last.get(cell, {}).items()):
            return False
        return not any(tt >= t and c == cell for tt, c in self._forbid.get(agent, ()))

    def static_after(self, agent: str) -> int:
        """From this step on nothing changes for ``agent`` except parks that already started."""
        f = max((tt for tt, _ in self._forbid.get(agent, ())), default=0)
        return max(self.horizon, f) + self.k_robust + 1
