"""M4 core: assignment, CBS / prioritized planning, CBBA consensus, delayed reservations, the execution guard."""

from __future__ import annotations

import itertools
import random

import pytest
from conftest import GEOM

from amr_swarm.core.actions import Act, Navigator, State
from amr_swarm.core.adg import Peer, blocker
from amr_swarm.core.assignment import FORBIDDEN, hungarian
from amr_swarm.core.battery import BatteryModel
from amr_swarm.core.cbba import CBBA
from amr_swarm.core.cbs import AgentTask, Infeasible, cbs, plan_fleet, prioritized
from amr_swarm.core.executor import ExecConfig, Executor
from amr_swarm.core.geometry import E, N, W
from amr_swarm.core.plan import Plan, find_conflicts
from amr_swarm.core.reservations import ReservationTable
from amr_swarm.core.st_astar import Goal, lower_bound, plan_path


# ------------------------------------------------------------------------------------------------- assignment
@pytest.mark.parametrize("seed", range(8))
def test_hungarian_matches_brute_force(seed):
    rng = random.Random(seed)
    n, m = rng.randint(1, 5), rng.randint(1, 5)
    cost = [[rng.choice([FORBIDDEN] + [rng.randint(0, 20)] * 4) for _ in range(m)] for _ in range(n)]
    got = hungarian(cost)
    assert len(got) == n and len({j for j in got if j >= 0}) == sum(1 for j in got if j >= 0)
    assert all(j < 0 or cost[i][j] != FORBIDDEN for i, j in enumerate(got))

    def value(assign):  # (pairs used, -cost): more pairs first, then cheaper
        pairs = [(i, j) for i, j in enumerate(assign) if j >= 0 and cost[i][j] != FORBIDDEN]
        return len(pairs), -sum(cost[i][j] for i, j in pairs)

    options = (a for a in itertools.product(range(-1, m), repeat=n)
               if len([j for j in a if j >= 0]) == len({j for j in a if j >= 0}))
    best = max(value(list(a)) for a in options)
    assert value(got) == best


# ------------------------------------------------------------------------------------------------- CBS
def _tasks(grid, specs):
    hn = Navigator(grid)  # the agents here see no stands at all (relaxed() adds the offload stands)
    out = []
    for i, (start, goals) in enumerate(specs):
        out.append(AgentTask(f"a{i}", Navigator(grid), start, goals, priority=-i, hnav=hn))
    return out


def test_cbs_resolves_head_on_corridor_conflict(open_grid):
    g = open_grid
    c = lambda col, row: g.index(col, row)  # noqa: E731
    specs = [(State(c(1, 5), E), [Goal(c(8, 5), frozenset({E}))]),
             (State(c(8, 5), W), [Goal(c(1, 5), frozenset({W}))])]
    agents = _tasks(g, specs)
    r = cbs(agents, 0, w=1.0, budget=5.0)
    assert r is not None and r.method == "cbs"
    assert not find_conflicts(list(r.plans.values()))
    assert r.cost >= r.lower_bound and r.cost <= r.lower_bound + 6  # one sidesteps: 2 x (turn, move, turn)


@pytest.mark.parametrize("seed", range(4))
def test_cbs_and_prioritized_are_conflict_free(seed, open_grid):
    g = open_grid
    rng = random.Random(seed)
    cells = rng.sample([g.index(cc, rr) for rr in range(1, 9) for cc in range(1, 9)], 12)
    specs = [(State(cells[i], rng.randrange(4)), [Goal(cells[6 + i])]) for i in range(6)]
    agents = _tasks(g, specs)
    for r in (cbs(agents, 0, w=1.2, budget=10.0), prioritized(agents, 0)):
        assert r is not None
        assert not find_conflicts(list(r.plans.values()))
        for a in agents:
            p = r.plans[a.name]
            assert p.states[0] == a.start and p.states[-1].cell == a.goals[-1].cell
        assert r.method == "prioritized" or r.cost <= 1.2 * sum(
            lower_bound(a.nav, a.start, a.goals) for a in agents) + 1e-9 or r.cost >= r.lower_bound


def test_cbs_w1_is_optimal_on_small_crossing(open_grid):
    """Two agents crossing at a cell: a moving robot holds both cells for its step, so the optimum adds two
    waits (the second robot enters the crossing only after the first has completely left it)."""
    g = open_grid
    c = lambda col, row: g.index(col, row)  # noqa: E731
    specs = [(State(c(2, 4), E), [Goal(c(6, 4))]), (State(c(4, 2), N), [Goal(c(4, 6))])]
    agents = _tasks(g, specs)
    r = cbs(agents, 0, w=1.0, budget=5.0)
    assert r is not None and not find_conflicts(list(r.plans.values()))
    alone = sum(plan_path(a.nav, a.name, a.start, 0, a.goals).cost() for a in agents)
    assert r.cost == alone + 2


def test_cbs_warm_start_and_infeasible(open_grid):
    g = open_grid
    c = lambda col, row: g.index(col, row)  # noqa: E731
    a = _tasks(g, [(State(c(1, 1), E), [Goal(c(5, 1))]), (State(c(1, 8), E), [Goal(c(5, 8))])])
    first = cbs(a, 0, budget=5.0)
    again = cbs(a, 0, budget=5.0, initial={"a0": first.plans["a0"]})
    assert again.plans["a0"].actions == first.plans["a0"].actions
    walled = Navigator(g, frozenset({c(4, 0), c(4, 1), c(4, 2), c(5, 2), c(6, 2), c(6, 1), c(6, 0)}))
    bad = [AgentTask("x", walled, State(c(1, 1), E), [Goal(c(5, 1))])]
    with pytest.raises(Infeasible):
        cbs(bad, 0, budget=1.0)
    assert plan_fleet(a, 0, budget=1.0) is not None


# ------------------------------------------------------------------------------------------------- CBBA
def _cbba_world(n_agents, n_tasks, seed, limit=2):
    rng = random.Random(seed)
    names = [f"r{i}" for i in range(n_agents)]
    pos = {a: rng.uniform(0, 100) for a in names}
    tpos = {f"t{j}": rng.uniform(0, 100) for j in range(n_tasks)}

    def score_for(a):
        def score(path):
            x, t, s = pos[a], 0.0, 0.0
            for j in path:
                t += abs(tpos[j] - x) + 1.0
                x = tpos[j]
                s += 100.0 * 0.98 ** t
            return s
        return score

    agents = {a: CBBA(a, names, limit) for a in names}
    for ag in agents.values():
        ag.set_tasks(tpos)
    return agents, score_for


def _run_cbba(agents, score_for, neighbours, rounds=60):
    t = 0.0
    for _ in range(rounds):
        changed = False
        for a, ag in agents.items():
            changed |= ag.build_bundle(score_for(a))
        t += 1.0
        msgs = {a: ag.message(t) for a, ag in agents.items()}
        before = {a: (dict(ag.z), list(ag.bundle)) for a, ag in agents.items()}
        for a, ag in agents.items():
            for k in neighbours(a):
                ag.receive(k, *msgs[k], t)
        changed |= any((dict(ag.z), list(ag.bundle)) != before[a] for a, ag in agents.items())
        if not changed:
            return True
    return False


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("topology", ["full", "line"])
def test_cbba_converges_to_conflict_free_assignment(seed, topology):
    agents, score_for = _cbba_world(4, 6, seed)
    names = list(agents)
    if topology == "full":
        nb = lambda a: [k for k in names if k != a]  # noqa: E731
    else:
        nb = lambda a: [names[i] for i in (names.index(a) - 1, names.index(a) + 1) if 0 <= i < len(names)]  # noqa: E731
    assert _run_cbba(agents, score_for, nb)
    z = [ag.assignment() for ag in agents.values()]
    assert all(zz == z[0] for zz in z), "agents disagree"
    owners = {}
    for a, ag in agents.items():
        assert len(ag.bundle) <= ag.limit
        for j in ag.bundle:
            assert z[0][j] == a
            assert j not in owners
            owners[j] = a
    assert all(z[0][j] in ("", owners.get(j, "")) for j in z[0])
    assert len(owners) == 6  # 4 agents x 2 >= 6 tasks: everything is assigned


def test_cbba_task_removal_and_new_task():
    agents, score_for = _cbba_world(3, 3, 7)
    nb = lambda a: [k for k in agents if k != a]  # noqa: E731
    assert _run_cbba(agents, score_for, nb)
    done = next(iter(agents["r0"].tasks))
    for ag in agents.values():
        ag.set_tasks(ag.tasks - {done})
    assert _run_cbba(agents, score_for, nb)
    assert all(done not in ag.bundle for ag in agents.values())


# ------------------------------------------------------------------------------------------------- reservations
def test_delayed_reservation_covers_late_execution(open_grid):
    g = open_grid
    nav = Navigator(g)
    s = State(g.index(2, 2), E)
    p = Plan.from_actions(nav, "b", 10, s, [Act.FWD, Act.FWD])
    res = ReservationTable()
    res.add(p, delay=2, from_step=11)
    assert res.free((g.index(2, 2),), 10, "a")           # step 10 already executed
    for t in (11, 12, 13):
        assert not res.free((g.index(3, 2),), t, "a")     # step 11 (3,2)->(4,2), held up to 2 steps later
    assert not res.can_hold(g.index(4, 2), 20, "a")


# ------------------------------------------------------------------------------------------------- guard
def test_guard_occupancy_and_same_step_rank(open_grid):
    g = open_grid
    nav = Navigator(g)
    a0 = State(g.index(2, 2), E)
    b0 = State(g.index(4, 2), W)
    pa = Plan.from_actions(nav, "a", 5, a0, [Act.FWD])   # a and b both enter (3,2) at step 5: inconsistent plans
    pb = Plan.from_actions(nav, "b", 5, b0, [Act.FWD])
    peers_for_a = {"b": Peer(pb, 5, -1, b0.cell, rank=1)}
    peers_for_b = {"a": Peer(pa, 5, -1, a0.cell, rank=0)}
    assert blocker(5, pa.footprints[0], "a", peers_for_a, my_rank=0) is None      # a ranks first
    assert blocker(5, pb.footprints[0], "b", peers_for_b, my_rank=1) == "a"       # b waits for a
    peers_for_b = {"a": Peer(pa, 5, 5, a0.cell, rank=0)}                          # a is executing step 5
    assert blocker(5, pb.footprints[0], "b", peers_for_b, my_rank=1) == "a"
    peers_for_b = {"a": Peer(pa, 6, -1, g.index(3, 2), rank=0)}                   # a stands in (3,2)
    assert blocker(5, pb.footprints[0], "b", peers_for_b, my_rank=1) == "a"
    peers_for_b = {"a": Peer(pa, 6, -1, g.index(3, 2), rank=0)}
    assert blocker(5, pb.footprints[0], "b", peers_for_b, my_rank=1, physical=False) is None


def test_executor_plan_start_retimes_a_late_robot(open_grid):
    g = open_grid
    nav = Navigator(g)
    s0 = State(g.index(2, 2), E)
    ex = Executor("r", g, GEOM, g.index(0, 0), s0, BatteryModel(), ExecConfig())
    ex.set_epoch(0.0)
    ex.adopt(Plan.from_actions(nav, "r", 0, s0, [Act.FWD, Act.FWD, Act.FWD]))
    k0, st = ex.plan_start(k_now=7)      # the robot never moved: it is 7 steps late
    assert (k0, st) == (8, s0)
    new = Plan.from_actions(nav, "r", 8, s0, [Act.TURN_L])
    ok, _ = ex.adopt(new, wait_fill=True)
    assert ok and ex.plan.t0 == 0 and ex.plan.actions[:8] == [Act.WAIT] * 8 and ex.plan.actions[8] == Act.TURN_L


def test_lift_up_while_loaded_is_skipped_and_failure_keeps_pallet(open_grid):
    """A plan made while a pickup was still running may contain a second LIFT_UP: it must be a no-op, and a failed
    pickup must never lower a pallet the robot already carries."""
    g = open_grid
    nav = Navigator(g)
    s0 = State(g.index(4, 4), E)
    ex = Executor("r", g, GEOM, g.index(0, 0), s0, BatteryModel(), ExecConfig())
    ex.set_epoch(0.0)
    ex.loaded, ex.lift_target = True, 0.04
    ex.adopt(Plan.from_actions(nav, "r", 0, s0, [Act.LIFT_UP, Act.WAIT]))
    pose = ex.rest_pose(s0)
    kinds = []
    for i in range(1, 200):
        out = ex.update(i * 0.02, pose, 0.04)
        kinds += [e.kind for e in out.events]
        assert out.lift == pytest.approx(0.04)
    assert "skipped" in kinds and "pickup" not in kinds and ex.loaded
    # a failed pickup while loaded (e.g. the request raced the first one) keeps the lift up
    ex2 = Executor("r", g, GEOM, g.index(0, 0), s0, BatteryModel(), ExecConfig())
    ex2.set_epoch(0.0)
    ex2.adopt(Plan.from_actions(nav, "r", 0, s0, [Act.LIFT_UP]))
    t, requested = 0.0, False
    while t < 3.0:
        t += 0.02
        out = ex2.update(t, pose, ex2.lift_target)
        if any(e.kind == "pickup" for e in out.events):
            requested = True
            ex2.loaded = True                     # the first pickup succeeded meanwhile ...
            ex2.service_done(False, "already carries it")  # ... and this request is refused
    assert requested and ex2.lift_target == pytest.approx(0.04)
    assert ex2.loaded_next
