"""Where a new order (stand + pallet) may appear (pure Python).

Rules (plan, "Order lifecycle"): an accessible cell that is nobody's home or offload cell, holds no stand, is not
occupied by a robot and is not used by any robot's remaining planned path (every robot except the assignee treats a
stand as an obstacle, so a stand appearing on a planned path would invalidate it), and that keeps the warehouse
connected: with the new stand, every home and offload cell must stay reachable from the common free area, and every
stand (new and existing) must keep a free N or S neighbour (order stands lie along Y and are entered N / S).

Cells within ``home_clearance`` cells (Chebyshev distance) of a robot's start cell are kept free of orders as well
(``near_cells``, passed as ``keep_out``), so the fleet does not serve the area next to its own parking row.

Connectivity is checked on cells (4-neighbourhood) over the free cells minus stands and private cells; turn
restrictions are ignored, so this is a necessary condition. The planners cope with the rest.
"""

from __future__ import annotations

from collections import deque

from .geometry import DIRS, E, N, S, W
from .grid import Grid


def _component(grid: Grid, seed: int, passable) -> set[int]:
    seen, q = {seed}, deque([seed])
    while q:
        c = q.popleft()
        for h in range(4):
            n = grid.neighbour(c, h)
            if n is not None and n not in seen and passable(n):
                seen.add(n)
                q.append(n)
    return seen


def connected_with(grid: Grid, stands: set[int], private: set[int]) -> bool:
    """Do all private cells and all stands stay reachable from one common free area?"""
    blocked = stands | private

    def passable(c: int) -> bool:
        return c not in blocked

    free_cells = [c for c in range(grid.cols * grid.rows) if grid.is_free(c) and c not in blocked]
    if not free_cells:
        return False
    # the common area is the component next to the first private cell (homes / offloads line the walls)
    anchor = None
    for p in sorted(private):
        for h in range(4):
            n = grid.neighbour(p, h)
            if n is not None and passable(n):
                anchor = n
                break
        if anchor is not None:
            break
    anchor = anchor if anchor is not None else free_cells[0]
    comp = _component(grid, anchor, passable)
    for p in private:
        if not any((n := grid.neighbour(p, h)) is not None and n in comp for h in range(4)):
            return False
    for s in stands:
        if not any((n := grid.neighbour(s, h)) is not None and n in comp for h in (N, S)):
            return False
    return True


def _key_states(grid: Grid, stands: set[int], private: set[int], dead: frozenset[int]):
    from .actions import Navigator, State  # local import: keeps this module light for the manager

    nav = Navigator(grid, frozenset(private | stands | dead), frozenset(stands | set(grid.offloads)))
    keys = []
    for h in grid.homes:
        n = grid.neighbour(h, E)
        if n is not None and n not in dead:
            keys.append(State(n, E))   # robots leave home forward (facing E) and come back in reverse
    for o in grid.offloads:
        n = grid.neighbour(o, W)
        if n is not None and n not in dead:
            keys.append(State(n, E))   # robots enter their offload forward, facing E
    alts = {c: [State(n, hh) for d in (N, S) if (n := grid.neighbour(c, d)) is not None
                and n not in private and n not in stands and n not in dead for hh in (N, S)] for c in stands}
    return nav, keys, alts


def _scc(nav, ref) -> set:
    back = nav.distances_to(ref.cell, frozenset({ref.h}))   # states that can reach ref
    fwd, q = {ref}, deque([ref])
    while q:
        st = q.popleft()
        for _, n in nav.successors(st):
            if n not in fwd:
                fwd.add(n)
                q.append(n)
    return fwd.intersection(back)


def main_component(grid: Grid, stands: set[int], private: set[int], dead: frozenset[int] = frozenset()) -> set:
    """The strongly connected set of (cell, heading) states holding the most home exits / offload entries."""
    nav, keys, _ = _key_states(grid, stands, private, dead)
    best, seen = set(), set()
    for k in keys:
        if k in seen:
            continue
        scc = _scc(nav, k)
        seen |= scc | {k}
        if len(scc.intersection(keys)) > len(best.intersection(keys)):
            best = scc
    return best


def heading_connected(grid: Grid, stands: set[int], private: set[int], dead: frozenset[int] = frozenset(),
                      required: set | None = None, new: int | None = None) -> bool:
    """The exact rule, in (cell, heading) space with the robots' motion rules (stands entered along their long axis only, no turn
    sweeping into a stand, the grid's turn mask): every home's exit state, every offload's entry state and at least
    one entry state of every stand must lie in one strongly connected set of states (so every robot can get
    everywhere it has to and back).

    ``dead``: cells blocked for good (killed robots). Such a robot may already have cut parts of the warehouse off;
    then ``required`` (the states that are still connected, see ``main_component``) limits the rule to what a new
    stand ``new`` could still break: only those keys and stands must stay connected (and ``new`` itself)."""
    nav, keys, alts = _key_states(grid, stands, private, dead)
    if required is not None:
        keys = [k for k in keys if k in required]
        alts = {c: a for c, a in alts.items() if c == new or any(x in required for x in a)}
    if not keys:
        return True
    scc = _scc(nav, keys[0])
    return all(k in scc for k in keys) and all(any(a in scc for a in alt) for alt in alts.values())


def candidates(grid: Grid, private: set[int], stands: set[int], busy: set[int]) -> list[int]:
    """Cells that pass the local rules (``busy``: robot cells and all remaining planned footprint cells)."""
    out = []
    for c in range(grid.cols * grid.rows):
        if not grid.is_free(c) or c in private or c in stands or c in busy or not grid.axis_ok(c, N):
            continue  # (an order stand lies along Y and is entered N / S: the cell must allow that)
        # a stand needs a free N or S neighbour to be entered at all
        if not any(grid.neighbour(c, h) is not None and grid.neighbour(c, h) not in private | stands
                   for h in (N, S)):
            continue
        out.append(c)
    return out


def near_cells(grid: Grid, centres, radius: int) -> frozenset[int]:
    """Cells at Chebyshev distance <= ``radius`` from any of ``centres`` (accessible or not)."""
    out = set()
    for i in centres:
        c0, r0 = grid.colrow(i)
        for r in range(max(0, r0 - radius), min(grid.rows, r0 + radius + 1)):
            for c in range(max(0, c0 - radius), min(grid.cols, c0 + radius + 1)):
                out.add(grid.index(c, r))
    return frozenset(out)


def pick_cell(grid: Grid, rng, private: set[int], stands: set[int], busy: set[int], tries: int = 50,
              dead: frozenset[int] = frozenset(), keep_out: frozenset[int] = frozenset()) -> int | None:
    """A random cell passing all rules, or None. ``dead``: cells blocked for good by killed robots; ``keep_out``:
    cells where no order may appear (they stay passable)."""
    dead = frozenset(dead)
    cand = candidates(grid, private | dead, stands, busy | dead | frozenset(keep_out))
    rng.shuffle(cand)
    required = main_component(grid, stands, private, dead) if dead else None
    for c in cand[:tries]:
        if not dead and not connected_with(grid, stands | {c}, private):
            continue  # (cheap pre-check; with killed robots the relative heading rule below decides alone)
        if heading_connected(grid, stands | {c}, private, dead, required, new=c):
            return c
    return None


__all__ = ["candidates", "connected_with", "heading_connected", "main_component", "near_cells", "pick_cell", "DIRS"]
