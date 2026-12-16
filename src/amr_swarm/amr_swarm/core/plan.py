"""Time-indexed plans and the conflict check shared by all planners and by the trace validation (pure Python).

A plan covers steps ``t0 .. t_end - 1``; ``states[k]`` is the state at time ``t0 + k`` and ``actions[k]`` /
``footprints[k]`` belong to step ``t0 + k``. Before ``t0`` the robot is taken to stand at ``states[0]`` and after
``t_end`` it stays (parks) at ``states[-1]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .actions import Act, Navigator, State


@dataclass
class Plan:
    agent: str
    t0: int
    states: list[State]
    actions: list[Act] = field(default_factory=list)
    footprints: list[tuple[int, ...]] = field(default_factory=list)

    @property
    def t_end(self) -> int:
        return self.t0 + len(self.actions)

    @classmethod
    def from_actions(cls, nav: Navigator, agent: str, t0: int, start: State, actions: list[Act]) -> "Plan":
        states, fps, s = [start], [], start
        for a in actions:
            fps.append(nav.footprint(s, a))
            n = nav.apply(s, a)
            if n is None:
                raise ValueError(f"{agent}: {a.name} not allowed in {s}")
            states.append(n)
            s = n
        return cls(agent, t0, states, list(actions), fps)

    @classmethod
    def stay(cls, agent: str, t0: int, s: State) -> "Plan":
        return cls(agent, t0, [s])

    def state_at(self, t: int) -> State:
        k = min(max(t - self.t0, 0), len(self.actions))
        return self.states[k]

    def action_at(self, t: int) -> Act:
        k = t - self.t0
        return self.actions[k] if 0 <= k < len(self.actions) else Act.WAIT

    def footprint_at(self, t: int) -> tuple[int, ...]:
        k = t - self.t0
        if 0 <= k < len(self.actions):
            return self.footprints[k]
        return (self.state_at(t).cell,)

    def truncated(self, t: int) -> "Plan":
        """The part of the plan up to time ``t`` (the robot then parks at ``state_at(t)``)."""
        k = min(max(t - self.t0, 0), len(self.actions))
        return Plan(self.agent, self.t0, self.states[:k + 1], self.actions[:k], self.footprints[:k])

    def suffix(self, t: int) -> "Plan":
        """The part of the plan from time ``t`` on (starts at ``state_at(t)``)."""
        k = min(max(t - self.t0, 0), len(self.actions))
        return Plan(self.agent, self.t0 + k, self.states[k:], self.actions[k:], self.footprints[k:])

    def cost(self) -> int:
        """Number of steps until the last non-WAIT action (waiting at the end does not count)."""
        n = len(self.actions)
        while n and self.actions[n - 1] == Act.WAIT:
            n -= 1
        return n


@dataclass(frozen=True)
class Conflict:
    t: int
    a: str
    b: str
    cells: tuple[int, ...]
    lag: int = 0
    """0: footprints of the same step overlap; k > 0: ``b``'s footprint of step t - k (k-robustness)."""


def find_conflicts(plans: list[Plan], k_robust: int = 0, t_from: int | None = None, t_to: int | None = None,
                   first_only: bool = False) -> list[Conflict]:
    """All pairwise footprint overlaps between ``t_from`` and ``t_to`` (defaults: the plans' span + 1)."""
    if not plans:
        return []
    t_from = min(p.t0 for p in plans) if t_from is None else t_from
    t_to = max(p.t_end for p in plans) + 1 if t_to is None else t_to
    out: list[Conflict] = []
    for t in range(t_from, t_to):
        occ: dict[int, str] = {}
        for p in plans:
            for c in p.footprint_at(t):
                other = occ.get(c)
                if other is not None and other != p.agent:
                    out.append(Conflict(t, other, p.agent, (c,)))
                    if first_only:
                        return out
                occ[c] = p.agent
        for lag in range(1, k_robust + 1):
            prev: dict[int, str] = {}
            for p in plans:
                for c in p.footprint_at(t - lag):
                    prev[c] = p.agent
            for p in plans:
                for c in p.footprint_at(t):
                    other = prev.get(c)
                    if other is not None and other != p.agent:
                        out.append(Conflict(t, p.agent, other, (c,), lag))
                        if first_only:
                            return out
    return out
