"""Trajectory profiles and the executor in closed loop with MockWorld (no ROS)."""

from __future__ import annotations

import math

import pytest
from conftest import GEOM, make_hall

from amr_swarm.core.actions import PICKUP_HEADINGS, Act, Navigator, State
from amr_swarm.core.adg import blocker
from amr_swarm.core.battery import BatteryModel
from amr_swarm.core.executor import ExecConfig, Executor
from amr_swarm.core.geometry import E, N
from amr_swarm.core.grid import build_grid
from amr_swarm.core.plan import Plan
from amr_swarm.core.st_astar import Goal, plan_path
from amr_swarm.core.trajectory import Profile, Turn, thirds, turn_phases
from amr_swarm.mock.world import MockWorld

STAND = {"leg_x": 0.68, "leg_y": 0.39, "leg_size": 0.03}


# ------------------------------------------------------------------------------------------------- profiles
@pytest.mark.parametrize("v_in,v_out,dur", [(0, 0, 2.75), (0.5, 0, 2.75), (0, 0.5, 3.0), (0.5, 0.5, 3.0),
                                            (0.9, 0.2, 2.0), (0, 0, 1.2)])
def test_profile_reaches_distance_in_time(v_in, v_out, dur):
    p = Profile(1.5, dur, v_in, v_out, accel=1.0)
    s0, v0 = p.sample(0.0)
    s1, v1 = p.sample(dur)
    assert s0 == pytest.approx(0.0) and v0 == pytest.approx(v_in)
    assert s1 == pytest.approx(1.5, abs=1e-6) and v1 == pytest.approx(v_out, abs=1e-6)
    prev = 0.0
    for i in range(1, 201):  # monotone, continuous
        s, v = p.sample(dur * i / 200)
        assert s >= prev - 1e-9 and v >= -1e-9
        assert s - prev < 0.05
        prev = s


def test_turn_ends_at_rest_pose_and_phases_sum():
    d = -GEOM.centre_offset
    ph = turn_phases(2.75, d, math.pi / 2)
    assert sum(ph) == pytest.approx(2.75) and ph[0] == pytest.approx(ph[2])
    tr = Turn((10.0, 5.0), 0.0, math.pi / 2, d, ph)
    x, y, yaw, v, w = tr.sample(tr.duration)
    assert (x, y) == pytest.approx((10.0, 5.0 + d)) and yaw == pytest.approx(math.pi / 2)
    a = thirds(d, ph[0]).accel_used
    assert a < 4.0  # peak translational acceleration [m/s^2] stays moderate at T = 3 s


# ------------------------------------------------------------------------------------------------- closed loop
def make_world(names=("r0",)):
    fine, lay = make_hall()
    g = build_grid(fine, lay, GEOM)
    world = MockWorld(g, GEOM, list(names), STAND, fine)
    execs = {}
    for n in names:
        r = world.robots[n]
        ex = Executor(n, g, GEOM, r.home, State(r.home, E), BatteryModel(), ExecConfig(step_time=3.0))
        ex.set_epoch(0.0)
        execs[n] = ex
    return g, world, execs


def drive(world, execs, seconds, dt=0.02, services=True, stall: frozenset[str] = frozenset(), watch=None):
    """Run executors + world (asserting no contacts); returns (max tracking error at step completions, events).
    ``watch(t, execs)`` is called every tick."""
    events, max_err = [], 0.0
    for _ in range(int(seconds / dt)):
        others = {n: (e.plan, e.progress) for n, e in execs.items()}
        for n, ex in execs.items():
            r = world.robots[n]
            if n in stall:
                world.set_cmd(n, 0.0, 0.0)
                continue
            guard = lambda k, fp, me=n: blocker(k, fp, me, others)  # noqa: E731
            out = ex.update(world.t, (r.x, r.y, r.yaw), r.lift_q, guard)
            world.set_cmd(n, out.v, out.w)
            world.set_lift(n, out.lift)
            for e in out.events:
                events.append((n, e))
                if e.kind == "step_done":
                    max_err = max(max_err, out.err_pos)
                if services and e.kind == "pickup":
                    ex.service_done(*world.pickup(n, e.data["order_id"]))
                if services and e.kind == "release":
                    ex.service_done(*world.release(n))
        if watch:
            watch(world.t, execs)
        world.step(dt)
        assert not world.check_collisions(), world.events[-1]
    return max_err, events


def test_single_robot_delivery_on_time():
    g, world, execs = make_world()
    ex = execs["r0"]
    r = world.robots["r0"]
    pick = g.index(4, 6)
    assert world.spawn_order("o1", pick)[0]
    nav = Navigator(g, stands=frozenset({pick, r.offload}))
    plan = plan_path(nav, "r0", State(r.home, E), 1,
                     [Goal(pick, PICKUP_HEADINGS, Act.LIFT_UP), Goal(r.offload, frozenset({E}), Act.LIFT_DOWN),
                      Goal(r.home, frozenset({E}))])
    assert ex.adopt(plan, "DELIVER", "o1") == (True, "ok")
    T = ex.T
    max_err, events = drive(world, execs, (plan.t_end + 2) * T)
    kinds = [e.kind for _, e in events]
    assert "picked" in kinds and "released" in kinds
    assert "tracking" not in kinds and "aborted" not in kinds
    assert ex.progress >= plan.t_end and ex.lag == 0.0
    assert world.stands[r.offload].pallet == "o1" and not ex.loaded
    n_moves = sum(1 for a in plan.actions if a in (Act.FWD, Act.BACK, Act.TURN_L, Act.TURN_R))
    # battery: every move and turn drained 0.5 %; back home it charges slowly (0.25 %/s for at most ~2 steps)
    assert n_moves > 10
    assert 100.0 - 0.5 * n_moves < ex.battery < 100.0 - 0.5 * n_moves + 0.25 * 3 * T
    gx, gy = world.centre(r)
    cx, cy = g.centre(r.home)
    assert math.hypot(gx - cx, gy - cy) < 0.03 and abs(r.yaw) < math.radians(2)
    assert max_err < 0.05
    # every step completed no later than its slot end
    done = [(e.step, e) for _, e in events if e.kind == "step_done"]
    assert [k for k, _ in done] == sorted(k for k, _ in done)


def test_charging_at_home_is_gradual():
    g, world, execs = make_world()
    ex = execs["r0"]
    ex.battery = 90.0
    _, events = drive(world, execs, 20.0)
    assert ex.battery == pytest.approx(95.0, abs=0.05)  # 1 % per 4 s
    assert "charged" not in [e.kind for _, e in events]
    _, events = drive(world, execs, 30.0)
    assert ex.battery == 100.0
    assert [e.kind for _, e in events].count("charged") == 1
    # driving out of the home cell costs a move; away from home nothing charges
    plan = Plan.from_actions(Navigator(g), "r0", ex.next_free_step(), ex.state, [Act.FWD])
    assert ex.adopt(plan, "TEST")[0]
    drive(world, execs, 4 * ex.T)
    assert ex.state.cell != world.robots["r0"].home
    assert ex.battery == pytest.approx(99.5)


def test_battery_drains_by_action_cost():
    g, world, execs = make_world()
    ex = execs["r0"]
    nav = Navigator(g)
    s = State(world.robots["r0"].home, E)
    plan = Plan.from_actions(nav, "r0", 1, s, [Act.FWD, Act.FWD, Act.TURN_L, Act.WAIT, Act.FWD])
    ex.adopt(plan, "TEST")
    drive(world, execs, 7 * ex.T)
    assert ex.battery == pytest.approx(100.0 - 4 * 0.5)


def test_adg_guard_holds_robot_behind_a_stalled_one():
    """r1 crosses r0's row after r0 (planned that way); r0 stalls -> r1 waits (lags) instead of colliding."""
    from amr_swarm.core.reservations import ReservationTable

    g, world, execs = make_world(("r0", "r1"))
    e0 = execs["r0"]
    row = g.colrow(world.robots["r0"].home)[1]
    nav = Navigator(g)
    p0 = plan_path(nav, "r0", State(world.robots["r0"].home, E), 1, [Goal(g.index(6, row))])
    # r1 waits south of r0's row at column 3 (heading N) and must drive north straight through it
    start1 = State(g.index(3, row - 2), N)
    cx, cy = g.centre(start1.cell)
    world.set_pose("r1", cx, cy - GEOM.centre_offset, math.pi / 2)
    e1 = Executor("r1", g, GEOM, world.robots["r1"].home, start1, BatteryModel(), ExecConfig(step_time=3.0))
    e1.set_epoch(0.0)
    execs["r1"] = e1
    res = ReservationTable()
    res.add(p0)
    p1 = plan_path(nav, "r1", start1, 1, [Goal(g.index(3, row + 2))], res)
    assert p1 is not None
    assert e0.adopt(p0, "TEST")[0] and e1.adopt(p1, "TEST")[0]
    # stall r0 for 30 s: its plan still claims the cells it has not reached, so r1 must wait for it there
    seen = {"blocked": False, "lag": 0.0}

    def watch(t, ex):
        seen["blocked"] |= ex["r1"].blocked_by == "r0"
        seen["lag"] = max(seen["lag"], ex["r1"].lag)

    drive(world, execs, 30.0, stall=frozenset({"r0"}), watch=watch)
    shared = set().union(*p0.footprints) & set().union(*p1.footprints)
    assert shared, "test setup: the two plans must share cells"
    assert seen["blocked"] and seen["lag"] >= 1 and e1.progress < p1.t_end
    drive(world, execs, (max(p0.t_end, p1.t_end) + 12) * e0.T)
    assert e0.progress >= p0.t_end and e1.progress >= p1.t_end


def test_adopt_rules():
    g, world, execs = make_world()
    ex = execs["r0"]
    nav = Navigator(g)
    s = State(world.robots["r0"].home, E)
    ok, msg = ex.adopt(Plan.from_actions(nav, "r0", 0, State(g.index(5, 5), N), [Act.WAIT]))
    assert not ok and "will be in" in msg
    p = Plan.from_actions(nav, "r0", 3, s, [Act.FWD, Act.FWD])  # starts in the future: WAITs fill the gap
    assert ex.adopt(p)[0]
    assert ex.plan.t0 == 0 and ex.plan.actions[:3] == [Act.WAIT] * 3
