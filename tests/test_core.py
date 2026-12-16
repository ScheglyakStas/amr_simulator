"""Actions, distances, space-time A*, reservations, conflicts, battery and collision geometry (no ROS)."""

from __future__ import annotations

import math
import random
import time
from collections import deque

import pytest
from conftest import GEOM, make_grid, make_hall

from amr_swarm.core.actions import Act, Navigator, State
from amr_swarm.core.battery import BatteryModel
from amr_swarm.core.collision import any_overlap, overlap, polygon_hits_map, robot_polygons, stand_polygons
from amr_swarm.core.geometry import DIRS, E, N, S, W, heading_yaw, rest_axle_offset, turn_poses
from amr_swarm.core.plan import Plan, find_conflicts
from amr_swarm.core.reservations import ReservationTable
from amr_swarm.core.st_astar import Goal, plan_path


# ------------------------------------------------------------------------------------------------- actions
def test_moves_turns_and_footprints(open_grid):
    g = open_grid
    nav = Navigator(g)
    c = g.index(5, 5)
    s = State(c, E)
    assert nav.apply(s, Act.FWD) == State(g.index(6, 5), E)
    assert nav.apply(s, Act.BACK) == State(g.index(4, 5), E)
    assert nav.apply(s, Act.TURN_L) == State(c, N)
    assert nav.apply(s, Act.TURN_R) == State(c, S)
    assert set(nav.footprint(s, Act.FWD)) == {c, g.index(6, 5)}
    # E -> N: tail swings from W to S
    assert set(nav.footprint(s, Act.TURN_L)) == {c, g.index(4, 5), g.index(5, 4)}
    # E -> S: tail swings from W to N
    assert set(nav.footprint(s, Act.TURN_R)) == {c, g.index(4, 5), g.index(5, 6)}
    assert nav.footprint(s, Act.WAIT) == (c,)


def test_blocked_and_stand_rules(open_grid):
    g = open_grid
    c, east, north = g.index(5, 5), g.index(6, 5), g.index(5, 6)
    nav = Navigator(g, blocked=frozenset({east}))
    assert nav.apply(State(c, E), Act.FWD) is None
    nav = Navigator(g, stands=frozenset({c}))
    assert nav.apply(State(c, N), Act.TURN_L) is None            # no turns in a stand
    # an order stand lies along Y: enter it only N / S
    assert nav.apply(State(g.index(4, 5), E), Act.FWD) is None
    assert nav.apply(State(g.index(5, 4), N), Act.FWD) == State(c, N)
    assert nav.apply(State(g.index(5, 6), N), Act.BACK) == State(c, N)
    # an offload stand lies along X: enter it only E / W
    off = g.offloads[0]
    w = g.neighbour(off, W)
    nav_off = Navigator(g, stands=frozenset({off}))
    assert nav_off.apply(State(w, E), Act.FWD) == State(off, E)
    assert nav_off.apply(State(off, N), Act.TURN_L) is None
    # no turn next to a stand that swings the tail into it: in (6, 5) heading E, the tail is over the stand (5, 5)
    assert nav.apply(State(east, E), Act.TURN_L) is None
    assert nav.apply(State(east, W), Act.TURN_L) is not None     # tail over (7, 5) and (6, 6): fine
    assert nav.apply(State(north, N), Act.TURN_L) is None        # tail swings from S (the stand) to E


def bfs_distance(nav: Navigator, s: State, cell: int, headings=None) -> int | None:
    """Forward BFS (independent of the reverse tables)."""
    if s.cell == cell and (headings is None or s.h in headings):
        return 0
    seen, q = {s: 0}, deque([s])
    while q:
        u = q.popleft()
        for _, v in nav.successors(u):
            if v not in seen:
                seen[v] = seen[u] + 1
                if v.cell == cell and (headings is None or v.h in headings):
                    return seen[v]
                q.append(v)
    return None


def test_reverse_distances_match_forward_bfs():
    g = make_grid(blocks=[(4.4, 6.1, 3.0, 12.0), (9.0, 12.2, 1.0, 2.9)])
    nav = Navigator(g, stands=frozenset({g.index(8, 8)}))
    rng = random.Random(1)
    cells = [i for i in range(g.cols * g.rows) if g.is_free(i)]
    for _ in range(40):
        s = State(rng.choice(cells), rng.randrange(4))
        goal = rng.choice(cells)
        hs = rng.choice([None, frozenset({E, W}), frozenset({N})])
        assert nav.distance(s, goal, hs) == bfs_distance(nav, s, goal, hs)


# ------------------------------------------------------------------------------------------------- A*
def test_astar_single_agent_is_optimal(open_grid):
    g = open_grid
    nav = Navigator(g)
    s = State(g.index(1, 1), E)
    goal = Goal(g.index(8, 6), frozenset({N}))
    p = plan_path(nav, "a", s, 0, [goal])
    assert p is not None
    assert p.cost() == nav.distance(s, goal.cell, goal.headings)
    assert p.states[-1].cell == goal.cell and p.states[-1].h == N


def test_goal_sequence_with_lifts(open_grid):
    g = open_grid
    nav = Navigator(g)
    s = State(g.index(0, 0), E)
    pick, drop, home = g.index(4, 4), g.index(9, 2), g.index(0, 0)
    goals = [Goal(pick, frozenset({E, W}), Act.LIFT_UP), Goal(drop, frozenset({E}), Act.LIFT_DOWN),
             Goal(home, frozenset({E}))]
    p = plan_path(nav, "a", s, 10, goals)
    assert p is not None and p.t0 == 10
    k_up, k_down = p.actions.index(Act.LIFT_UP), p.actions.index(Act.LIFT_DOWN)
    assert p.states[k_up].cell == pick and p.states[k_up].h in (E, W)
    assert p.states[k_down].cell == drop and p.states[k_down].h == E
    assert k_up < k_down and p.states[-1] == State(home, E)
    legs = (nav.distance(s, pick, frozenset({E, W})) +
            min(nav.distance(State(pick, h), drop, frozenset({E})) for h in (E, W)) +
            nav.distance(State(drop, E), home, frozenset({E})))
    assert p.cost() >= legs + 2  # exact optimum also depends on the heading at the pickup


def brute_force_arrival(nav, s, t0, goal: Goal, res: ReservationTable, agent: str, t_max: int) -> int | None:
    """Earliest time at which `agent` can be at the goal and hold it, by exhaustive BFS over (state, t)."""
    frontier = {s}
    for t in range(t0, t_max + 1):
        for u in frontier:
            if goal.reached(u) and res.can_hold(u.cell, t, agent):
                return t
        nxt = set()
        for u in frontier:
            if res.free((u.cell,), t, agent):
                nxt.add(u)
            for act, v in nav.successors(u):
                if res.free(nav.footprint(u, act), t, agent):
                    nxt.add(v)
        frontier = nxt
    return None


@pytest.mark.parametrize("seed", range(12))
def test_astar_matches_brute_force_with_reservations(seed):
    rng = random.Random(seed)
    g = make_grid(bounds=(0.0, 9.0, 0.0, 9.0), blocks=[(3.1, 4.4, 1.6, 7.4)])  # 6 x 6 with a wall piece
    nav = Navigator(g)
    cells = [i for i in range(g.cols * g.rows) if g.is_free(i)]
    res = ReservationTable()
    for k in range(3):  # random other agents, planned one after another (prioritized)
        a, b = rng.sample(cells, 2)
        p = plan_path(nav, f"o{k}", State(a, rng.randrange(4)), 0, [Goal(b)], res)
        if p is not None:
            res.add(p)
    occupied = {p.states[0].cell for p in res.plans()} | {p.states[-1].cell for p in res.plans()}
    free_cells = [c for c in cells if c not in occupied]
    s = State(rng.choice(free_cells), rng.randrange(4))
    goal = Goal(rng.choice(free_cells))
    p = plan_path(nav, "me", s, 0, [goal], res, max_steps=80)
    bf = brute_force_arrival(nav, s, 0, goal, res, "me", 80)
    if bf is None:
        assert p is None
    else:
        assert p is not None and p.t_end == bf
        assert not find_conflicts(res.plans() + [p])


def test_unreachable_goal_terminates(open_grid):
    g = open_grid
    target = g.index(5, 5)
    nav = Navigator(g, blocked=frozenset({target}))
    t0 = time.time()
    assert plan_path(nav, "a", State(g.index(0, 0), E), 0, [Goal(target)]) is None
    # parked forever by someone else: goal never holdable, search must stop thanks to the time collapse
    res = ReservationTable()
    res.add(Plan.stay("b", 0, State(target, E)))
    assert plan_path(Navigator(g), "a", State(g.index(0, 0), E), 0, [Goal(target)], res) is None
    assert time.time() - t0 < 5.0


def test_hold_waits_until_cell_is_free_forever(open_grid):
    g = open_grid
    nav = Navigator(g)
    target = g.index(3, 0)
    # b passes through the target late (steps 20.. ) and then leaves
    res = ReservationTable()
    b_start = State(g.index(9, 9), W)
    pb = plan_path(nav, "b", b_start, 0, [Goal(g.index(3, 0)), Goal(g.index(0, 9))], res)
    res.add(pb)
    last_b = max(pb.t0 + k for k, fp in enumerate(pb.footprints) if target in fp)
    pa = plan_path(nav, "a", State(g.index(2, 0), E), 0, [Goal(target)], res)
    assert pa is not None and pa.t_end > last_b
    assert not find_conflicts([pa, pb])


# ------------------------------------------------------------------------------------------------- conflicts
def test_conflict_detection(open_grid):
    g = open_grid
    nav = Navigator(g)
    a0, a1 = State(g.index(2, 2), E), State(g.index(3, 2), W)
    swap = [Plan.from_actions(nav, "a", 0, a0, [Act.FWD]), Plan.from_actions(nav, "b", 0, a1, [Act.FWD])]
    assert find_conflicts(swap)
    # following into a cell being vacated in the same step is a footprint overlap
    follow = [Plan.from_actions(nav, "a", 0, a0, [Act.FWD]),
              Plan.from_actions(nav, "b", 0, State(g.index(3, 2), E), [Act.FWD])]
    assert find_conflicts(follow)
    # a turn whose tail swings into a neighbour held by another robot
    turn = [Plan.from_actions(nav, "a", 0, State(g.index(3, 2), E), [Act.TURN_L]), Plan.stay("b", 0, a0)]
    assert find_conflicts(turn)
    # one cell apart moving in convoy: fine
    convoy = [Plan.from_actions(nav, "a", 0, State(g.index(1, 2), E), [Act.FWD, Act.FWD]),
              Plan.from_actions(nav, "b", 0, State(g.index(3, 2), E), [Act.FWD, Act.FWD])]
    assert not find_conflicts(convoy)
    gap1 = [Plan.from_actions(nav, "a", 0, State(g.index(1, 2), E), [Act.WAIT, Act.FWD]),
            Plan.from_actions(nav, "b", 0, State(g.index(2, 2), E), [Act.FWD, Act.FWD])]
    assert not find_conflicts(gap1)
    assert find_conflicts(gap1, k_robust=1)


@pytest.mark.parametrize("seed", range(6))
def test_prioritized_planning_is_conflict_free(seed):
    # prioritized planning is incomplete (an earlier agent may park on a later one's only route), so this checks
    # that everything it plans is conflict-free and that most agents get a plan on an open layout
    rng = random.Random(100 + seed)
    g = make_grid(blocks=[(6.1, 7.4, 4.6, 10.4)])
    cells = [i for i in range(g.cols * g.rows) if g.is_free(i)]
    starts = rng.sample(cells, 8)
    goals = rng.sample([c for c in cells if c not in starts], 8)
    res = ReservationTable()
    plans = []
    for k, (s, t) in enumerate(zip(starts, goals)):
        others = frozenset(starts[j] for j in range(len(starts)) if j != k)  # others' start cells are "homes"
        nav = Navigator(g, blocked=others - {t})
        p = plan_path(nav, f"r{k}", State(s, rng.randrange(4)), 0, [Goal(t)], res, max_steps=200)
        if p is not None:
            res.add(p)
            plans.append(p)
    assert len(plans) >= 6
    assert not find_conflicts(plans)


def test_warehouse_crossing_is_fast(warehouse_grid):
    g = warehouse_grid
    nav = Navigator(g)
    home, offload = g.homes[0], g.offloads[0]
    far = max((i for i in range(g.cols * g.rows) if g.is_free(i)), key=lambda i: g.colrow(i)[1])
    t0 = time.time()
    p = plan_path(nav, "r0", State(home, E), 0,
                  [Goal(far, frozenset({E, W}), Act.LIFT_UP), Goal(offload, frozenset({E}), Act.LIFT_DOWN),
                   Goal(home, frozenset({E}))])
    dt = time.time() - t0
    assert p is not None
    assert dt < 2.0, f"{dt:.2f}s"


# ------------------------------------------------------------------------------------------------- battery
def test_battery_model():
    b = BatteryModel(move_cost=0.5, turn_cost=0.5, reserve=10.0)
    assert b.actions_cost([Act.FWD, Act.TURN_L, Act.WAIT, Act.LIFT_UP, Act.BACK]) == 1.5
    assert b.can_afford(100.0, 60, 60, 59)          # 179 steps = 89.5 % -> 10.5 % left
    assert not b.can_afford(100.0, 60, 60, 61)      # 90.5 % -> 9.5 % left < reserve
    assert not b.can_afford(100.0, 10, None)


# ------------------------------------------------------------------------------------------------- geometry
def cell_pose(g, cell: int, h: int):
    cx, cy = g.centre(cell)
    dx, dy = rest_axle_offset(GEOM, h)
    return cx + dx, cy + dy, heading_yaw(h)


def test_resting_robot_fits_its_cell_and_neighbours_dont_touch(open_grid):
    g = open_grid
    fine, _ = make_hall()
    for h in range(4):
        c = g.index(4, 4)
        loaded = robot_polygons(GEOM, cell_pose(g, c, h), loaded=True)
        assert not any(polygon_hits_map(p, fine) for p in loaded)
        for d in range(4):
            n = g.index(4 + DIRS[d][0], 4 + DIRS[d][1])
            for h2 in range(4):
                assert not any_overlap(loaded, robot_polygons(GEOM, cell_pose(g, n, h2), loaded=True)), (h, d, h2)


def test_turn_sweep_matches_footprint_model(open_grid):
    """A turning robot can hit a robot parked lengthwise in a swept neighbour (so the footprint reserves those
    neighbours), never one in the cell ahead or a diagonal cell, and it hits stand legs in swept neighbours."""
    g = open_grid
    c = g.index(4, 4)
    cx, cy = g.centre(c)
    swept = [robot_polygons(GEOM, (cx + pose[0], cy + pose[1], pose[2]), loaded=True)
             for pose in turn_poses(GEOM, E, left=True)]  # E -> N: the tail sweeps W and S

    def hits(cell, h):
        other = robot_polygons(GEOM, cell_pose(g, cell, h), loaded=True)
        return any(any_overlap(ps, other) for ps in swept)

    west, south = g.index(3, 4), g.index(4, 3)
    assert hits(west, E) and hits(south, N)                 # lengthwise in a swept neighbour: collision
    assert not hits(g.index(5, 4), E) and not hits(g.index(4, 5), N)  # ahead / end-heading side: free
    assert not any(hits(g.index(3, 3), h) for h in range(4))           # diagonal: free
    legs = stand_polygons(*g.centre(west), 0.68, 0.39, 0.03)
    assert any(any_overlap(ps, legs) for ps in swept)       # stand in a swept neighbour: legs hit


def test_overlap_basics():
    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert overlap(sq, [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)])
    assert not overlap(sq, [(1.0, 0), (2, 0), (2, 1), (1.0, 1)])  # touching
    rot = [(2 + math.cos(a), math.sin(a)) for a in (0.3, 1.87, 3.44, 5.01)]
    assert not overlap(sq, [(x + 1.2, y) for x, y in rot])
