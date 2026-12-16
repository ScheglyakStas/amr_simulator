"""Battery model (pure Python).

Moves and turns cost ``move_cost`` / ``turn_cost`` percent each (config ``battery``; the user set 0.5 % for both);
waits and lifts are free. A robot in its home cell recharges at ``charge_rate`` percent per second of sim time
(config; the user set 1 % per 4 s, i.e. 0.25 %/s) up to 100 %; it may leave before it is full. A robot accepts a task only if its
battery covers the trip here -> pickup -> offload -> home plus ``reserve`` (the **reachability rule**); estimates
use the shortest (cell, heading) distances, so waits and detours are covered by the reserve.
"""

from __future__ import annotations

from dataclasses import dataclass

from .actions import MOVES, TURNS, Act


@dataclass(frozen=True)
class BatteryModel:
    move_cost: float = 0.5
    turn_cost: float = 0.5
    reserve: float = 10.0
    full: float = 100.0
    charge_rate: float = 0.25   # [%/s] while in the home cell

    def action_cost(self, act: Act) -> float:
        if act in MOVES:
            return self.move_cost
        if act in TURNS:
            return self.turn_cost
        return 0.0

    def actions_cost(self, actions) -> float:
        return sum(self.action_cost(a) for a in actions)

    def steps_cost(self, n_steps: int) -> float:
        """Upper bound of the cost of ``n_steps`` moves / turns (distance tables count both as one step)."""
        return n_steps * max(self.move_cost, self.turn_cost)

    def can_afford(self, battery: float, *legs: int | None) -> bool:
        """Does ``battery`` cover the given legs (each a step count from the distance tables; None = unreachable)
        plus the reserve?"""
        if any(leg is None for leg in legs):
            return False
        return battery - self.steps_cost(sum(legs)) >= self.reserve

    def after(self, battery: float, act: Act) -> float:
        return battery - self.action_cost(act)

    def charged(self, battery: float, dt: float) -> float:
        """Level after charging ``dt`` seconds at home."""
        return min(self.full, battery + self.charge_rate * max(0.0, dt))
