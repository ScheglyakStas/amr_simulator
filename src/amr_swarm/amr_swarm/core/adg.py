"""Execution guard: action dependencies (after Hönig et al., "Persistent and robust execution of MAPF schedules",
2019) plus a physical-occupancy safety net.

Plans are consistent on a *logical* step timeline; physical execution may drift (a robot that is blocked or slow
falls behind the clock). Ordering is kept by the ADG rule: before a robot starts the action of step k, every other
robot whose plan uses one of that action's footprint cells at an earlier step k' < k must have completed step k'.
Robots report ``progress`` = the first step they have not completed.

For a consistent (conflict-free) set of plans that rule alone is safe and deadlock-free. Distributed planners can
briefly publish inconsistent plans (two agents replanning at the same moment, a swap reaching its victim late, a
failed pickup that stops a robot early), so two more checks keep such plans from colliding:

* **occupancy**: never start a step whose footprint contains a cell another robot holds right now (the footprint of
  the step it is executing, or its cell when it stands still);
* **same step**: if another robot's plan uses one of the cells at the same step k and has not completed it, the
  robot with the lower ``rank`` (robot index) goes first.

Neither check ever fires for consistent plans that are executed on time; they turn a planning inconsistency into
waiting (a ``BLOCKED`` robot), which the strategies resolve by replanning.
"""

from __future__ import annotations

from dataclasses import dataclass

from .plan import Plan


@dataclass
class Peer:
    plan: Plan | None
    progress: int
    executing: int = -1          # step being executed, -1 = none
    cell: int | None = None      # cell of its logical state at ``progress`` (None = unknown: taken from the plan)
    rank: int = 0                # same-step ties: lower rank goes first
    fixed: tuple[int, ...] = ()  # cells it blocks for good (a killed robot's body)

    def held(self) -> tuple[int, ...]:
        """Cells the robot physically holds now."""
        if self.fixed:
            return self.fixed
        p = self.plan
        if p is not None and self.executing >= 0 and p.t0 <= self.executing < p.t_end:
            return p.footprints[self.executing - p.t0]
        if self.cell is not None:
            return (self.cell,)
        if p is not None:
            return (p.state_at(self.progress).cell,)
        return ()


def _peer(v) -> Peer:
    if isinstance(v, Peer):
        return v
    plan, progress = v
    return Peer(plan, progress)


def blocker(k: int, cells, me: str, others: dict, my_rank: int = 0, physical: bool = True) -> str | None:
    """Name of a robot ``me`` has to wait for before starting step ``k`` with footprint ``cells``, else None.

    ``others``: name -> ``Peer`` (or ``(plan, progress)``, ADG rule only).
    """
    cells = set(cells)
    for name, v in others.items():
        if name == me:
            continue
        o = _peer(v)
        plan = o.plan
        if plan is not None:
            lo, hi = max(o.progress, plan.t0), min(k, plan.t_end)
            for kk in range(lo, hi):
                if cells.intersection(plan.footprints[kk - plan.t0]):
                    return name
        if not physical or not isinstance(v, Peer):
            continue
        if cells.intersection(o.held()):
            return name
        if plan is not None and o.rank < my_rank and o.progress <= k < plan.t_end and k >= plan.t0 \
                and cells.intersection(plan.footprints[k - plan.t0]):
            return name
    return None
