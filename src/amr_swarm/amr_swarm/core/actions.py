"""Grid actions, their footprints and an agent's view of the grid (pure Python).

Every action takes one step. During step t (from time t to t + 1) a robot occupies its **footprint**:

* ``WAIT`` / ``LIFT_UP`` / ``LIFT_DOWN``: its cell;
* ``FWD`` / ``BACK``: the cell it leaves and the cell it enters (both, for the whole step);
* ``TURN_L`` / ``TURN_R``: its cell plus the neighbours behind the start and the end heading, which the tail swings
  through (the turn sweeps 1.085 m around the cell centre, see ``geometry.turn_poses``).

Two robots conflict when their footprints of the same step share a cell. Because a moving robot holds both cells,
this already rules out swaps and "following" into a cell that is being vacated during the same step.

Static rules (see the plan, "Pallet geometry"):

* ``blocked`` cells may not be entered (other robots' private cells, stands not assigned to this agent);
* in a **stand** cell the robot's heading follows the stand's long axis (order stands: N / S, offload stands:
  E / W; it enters and leaves along that axis) and it never turns;
* no turn whose swept neighbours contain a stand (the tail would hit the stand's legs);
* turns must be allowed by the grid's turn mask (static obstacles).
"""

from __future__ import annotations

from collections import deque
from enum import IntEnum
from typing import NamedTuple

import math

from .geometry import E, N, S, W
from .grid import Grid


class Act(IntEnum):
    WAIT = 0
    FWD = 1
    BACK = 2
    TURN_L = 3
    TURN_R = 4
    LIFT_UP = 5
    LIFT_DOWN = 6


MOVES = (Act.FWD, Act.BACK)
TURNS = (Act.TURN_L, Act.TURN_R)
LIFTS = (Act.LIFT_UP, Act.LIFT_DOWN)
X_HEADINGS = frozenset((E, W))
Y_HEADINGS = frozenset((N, S))
# Order stands (and their pallets) lie along Y, so they fit the N-S aisles between the racks: a robot picks a pallet up
# driving N or S. Offload stands on the +X wall lie along X (entered heading E).
PICKUP_HEADINGS = Y_HEADINGS
ORDER_STAND_YAW = math.pi / 2


class State(NamedTuple):
    """(cell, heading). A named tuple: hashed and compared in C (the planners hash millions of states)."""
    cell: int
    h: int


def turned(h: int, act: Act) -> int:
    return (h + 1) % 4 if act == Act.TURN_L else (h - 1) % 4


class Navigator:
    """One agent's static view of the grid: which transitions it may take.

    ``blocked``: cells this agent may not enter. ``stands``: cells holding a stand (X-only, no turns, and no turns
    next to them that swing the tail into them). Build a new navigator when these sets change (cheap: the grid has a
    few thousand (cell, heading) states).
    """

    def __init__(self, grid: Grid, blocked: frozenset[int] = frozenset(), stands: frozenset[int] = frozenset()):
        self.grid = grid
        self.blocked = frozenset(blocked)
        self.stands = frozenset(stands)
        self._offloads = frozenset(grid.offloads)
        self._succ: dict[State, list[tuple[Act, State]]] = {}
        self._fp: dict[tuple[State, Act], tuple[int, ...]] = {}
        self._dist: dict[tuple[int, frozenset[int]], dict[State, int]] = {}
        self._pred: dict[State, list[State]] | None = None

    # ---- transitions
    def enterable(self, cell: int | None) -> bool:
        return cell is not None and cell not in self.blocked

    def move_target(self, s: State, act: Act) -> int | None:
        d = s.h if act == Act.FWD else (s.h + 2) % 4
        n = self.grid.neighbour(s.cell, d)
        if not self.enterable(n):
            return None
        if not self.grid.move_ok(s.cell, d) or not self.grid.axis_ok(n, s.h):
            return None  # the real geometry (a rack reaching into the cell) forbids it, see grid.motion
        for c in (n, s.cell):  # into or out of a stand only along its long axis
            if c in self.stands and s.h not in self.stand_headings(c):
                return None
        return n

    def stand_headings(self, cell: int) -> frozenset[int]:
        """Headings a robot may have in a stand cell: along X for the offload stands, along Y for order stands."""
        return X_HEADINGS if cell in self._offloads else PICKUP_HEADINGS

    def turn_ok(self, s: State, act: Act) -> bool:
        if s.cell in self.stands or not self.grid.can_turn(s.cell, s.h, act == Act.TURN_L):
            return False
        return not any(c in self.stands for c in self.turn_swept(s, act))

    def turn_swept(self, s: State, act: Act) -> tuple[int, ...]:
        """Neighbours the tail swings through: behind the start and behind the end heading."""
        h2 = turned(s.h, act)
        out = []
        for h in (s.h, h2):
            n = self.grid.neighbour(s.cell, (h + 2) % 4)
            if n is not None:
                out.append(n)
        return tuple(out)

    def successors(self, s: State) -> list[tuple[Act, State]]:
        """Moves and turns from ``s`` (WAIT and lifts are always possible and not listed)."""
        out = self._succ.get(s)
        if out is None:
            out = []
            for act in MOVES:
                n = self.move_target(s, act)
                if n is not None:
                    out.append((act, State(n, s.h)))
            for act in TURNS:
                if self.turn_ok(s, act):
                    out.append((act, State(s.cell, turned(s.h, act))))
            self._succ[s] = out
        return out

    def apply(self, s: State, act: Act) -> State | None:
        """Next state, or None if the action is not allowed here."""
        if act in (Act.WAIT, *LIFTS):
            return s
        for a, n in self.successors(s):
            if a == act:
                return n
        return None

    def footprint(self, s: State, act: Act) -> tuple[int, ...]:
        key = (s, act)
        fp = self._fp.get(key)
        if fp is None:
            if act in MOVES:
                n = self.move_target(s, act)
                fp = (s.cell,) if n is None else (s.cell, n)
            elif act in TURNS:
                fp = (s.cell, *self.turn_swept(s, act))
            else:
                fp = (s.cell,)
            self._fp[key] = fp
        return fp

    def states(self) -> list[State]:
        g = self.grid
        return [State(g.index(c, r), h) for r in range(g.rows) for c in range(g.cols)
                if g.accessible[r, c] and g.index(c, r) not in self.blocked for h in range(4)]

    # ---- distances
    def distances_to(self, cell: int, headings: frozenset[int] | None = None) -> dict[State, int]:
        """Fewest moves + turns from every state to (cell, h in headings) (reverse BFS, unit cost; cached).
        States that cannot reach the goal are absent."""
        headings = frozenset(range(4)) if headings is None else frozenset(headings)
        key = (cell, headings)
        d = self._dist.get(key)
        if d is not None:
            return d
        if self._pred is None:
            self._pred = {}
            for s in self.states():
                for _, n in self.successors(s):
                    self._pred.setdefault(n, []).append(s)
        pred = self._pred
        d = {}
        q = deque()
        for h in headings:
            g = State(cell, h)
            if cell not in self.blocked and self.grid.is_free(cell):
                d[g] = 0
                q.append(g)
        while q:
            s = q.popleft()
            for p in pred.get(s, ()):
                if p not in d:
                    d[p] = d[s] + 1
                    q.append(p)
        self._dist[key] = d
        return d

    def distance(self, s: State, cell: int, headings: frozenset[int] | None = None) -> int | None:
        return self.distances_to(cell, headings).get(s)


def relaxed(grid: Grid) -> Navigator:
    """The least restricted view of the grid that any robot has: no stands except the offload stands (always
    there) and no private cells. Its distances are lower bounds for every robot at any time (admissible heuristic
    tables that never need recomputing)."""
    return Navigator(grid, frozenset(), frozenset(grid.offloads))
