"""MockWorld: kinematics, scene-service contract, collision detection (no ROS)."""

from __future__ import annotations

import math

import pytest
from conftest import GEOM, make_hall

from amr_swarm.core.geometry import E, N, W, heading_yaw, rest_axle_offset, turn_poses
from amr_swarm.core.grid import build_grid
from amr_swarm.mock.world import MockWorld

STAND = {"leg_x": 0.68, "leg_y": 0.39, "leg_size": 0.03}


@pytest.fixture
def world():
    fine, lay = make_hall()
    g = build_grid(fine, lay, GEOM)
    return MockWorld(g, GEOM, ["r0", "r1", "r2"], STAND, fine)


def run(w: MockWorld, seconds: float, dt: float = 0.01) -> None:
    for _ in range(int(round(seconds / dt))):
        w.step(dt)


def place(w: MockWorld, name: str, cell: int, h: int) -> None:
    cx, cy = w.grid.centre(cell)
    dx, dy = rest_axle_offset(GEOM, h)
    w.set_pose(name, cx + dx, cy + dy, heading_yaw(h))


def test_spawn_at_homes_heading_east(world):
    w = world
    for i, (n, r) in enumerate(w.robots.items()):
        assert r.home == w.grid.homes[i] and r.offload == w.grid.offloads[i]
        gx, gy = w.centre(r)
        cx, cy = w.grid.centre(r.home)
        assert math.hypot(gx - cx, gy - cy) < 1e-9 and r.yaw == 0.0
        assert w.stands[r.offload].kind == "offload"
    assert not w.check_collisions()


def test_kinematics_straight_and_spin(world):
    w = world
    r = w.robots["r0"]
    x0 = r.x
    w.set_cmd("r0", 0.5, 0.0)
    run(w, 2.0)
    w.set_cmd("r0", 0.0, 0.0)
    run(w, 1.0)
    assert r.x - x0 == pytest.approx(1.0, abs=0.01)  # first-order lag: what it loses at the start it coasts at the end
    yaw0, (px, py) = r.yaw, (r.x, r.y)
    w.set_cmd("r0", 0.0, math.pi / 2)
    run(w, 1.0)
    w.set_cmd("r0", 0.0, 0.0)
    run(w, 1.0)
    assert math.degrees(r.yaw - yaw0) == pytest.approx(90.0, abs=0.5)
    assert math.hypot(r.x - px, r.y - py) < 1e-6  # pivots about the axle


def test_three_phase_turn_returns_to_cell_centre(world):
    """Follow turn_poses with the unicycle (back d, rotate, forward d): geometric centre back on the cell centre."""
    w = world
    r = w.robots["r1"]
    cell = r.home
    poses = turn_poses(GEOM, E, left=True)
    d = -GEOM.centre_offset
    for v, wz, secs in ((-d, 0.0, 1.0), (0.0, math.pi / 2, 1.0), (d, 0.0, 1.0)):
        w.set_cmd("r1", v, wz)
        run(w, secs, dt=0.001)
        w.set_cmd("r1", 0.0, 0.0)
        run(w, 0.5, dt=0.001)
    gx, gy = w.centre(r)
    cx, cy = w.grid.centre(cell)
    assert math.hypot(gx - cx, gy - cy) < 0.02
    assert math.degrees(r.yaw) == pytest.approx(90.0, abs=1.0)
    assert len(poses) > 10


def test_order_lifecycle(world):
    w = world
    g = w.grid
    pick = g.index(5, 5)
    assert w.spawn_order("o1", pick) == (True, "ok")
    assert not w.spawn_order("o1", g.index(6, 6))[0]               # duplicate id
    assert not w.spawn_order("o2", pick)[0]                        # stand already there
    assert not w.spawn_order("o3", w.robots["r0"].home)[0]         # private cell
    # pickup preconditions
    assert "m from the centre" in w.pickup("r0", "o1")[1]
    place(w, "r0", pick, N)  # order stands lie along Y
    assert "not raised" in w.pickup("r0", "o1")[1]
    w.set_lift("r0", 0.04)
    run(w, 0.5)
    w.robots["r0"].yaw += math.radians(10)
    assert "heading" in w.pickup("r0", "o1")[1]
    place(w, "r0", pick, N)  # order stands lie along Y
    assert w.pickup("r0", "o1") == (True, "ok")
    assert pick not in w.stands and w.pallets["o1"].on == "r0"
    # carried pallet follows the lift centre
    w.set_cmd("r0", -0.5, 0.0)
    run(w, 1.0)
    w.set_cmd("r0", 0.0, 0.0)
    run(w, 0.5)
    lx, ly = w.lift_centre(w.robots["r0"])
    assert (w.pallets["o1"].x, w.pallets["o1"].y) == pytest.approx((lx, ly))
    # release only on the own offload stand, heading E
    assert not w.release("r0")[0]
    place(w, "r0", w.robots["r0"].offload, W)
    assert "heading" in w.release("r0")[1]
    place(w, "r0", w.robots["r0"].offload, E)
    assert w.release("r0") == (True, "ok")
    off = w.stands[w.robots["r0"].offload]
    assert off.pallet == "o1" and w.robots["r0"].delivered == "o1"
    # the delivered pallet disappears when r0 picks up its next one
    pick2 = g.index(3, 7)
    assert w.spawn_order("o2", pick2)[0]
    place(w, "r0", pick2, N)
    assert w.pickup("r0", "o2") == (True, "ok (removed delivered pallet o1)")
    assert "o1" not in w.pallets and off.pallet is None


def test_collisions(world):
    w = world
    g = w.grid
    place(w, "r0", g.index(5, 5), E)
    place(w, "r1", g.index(6, 5), W)
    assert not w.check_collisions()                      # neighbours at rest: no contact
    # facing each other with the axles 0.5 m apart: r1's nose (0.40 m ahead of its axle) is inside r0's front
    w.set_pose("r1", w.robots["r0"].x + 0.5, w.robots["r0"].y, math.pi)
    ev = w.check_collisions()
    assert [(c.kind, c.a, c.b) for c in ev] == [("robot-robot", "r0", "r1")]
    assert not w.check_collisions()                      # reported once while the contact lasts
    place(w, "r1", g.index(6, 5), W)
    w.check_collisions()
    # into the east wall
    place(w, "r2", g.index(9, 2), E)
    w.set_pose("r2", w.robots["r2"].x + 0.5, w.robots["r2"].y, 0.0)
    assert any(c.kind == "robot-static" and c.a == "r2" for c in w.check_collisions())
    # driving through a stand cell along X clears the legs; turning inside it hits them (mid-turn pose: axle over
    # the cell centre, yaw 45 deg, tail towards the south-west leg)
    stand_cell = g.index(2, 8)
    assert w.spawn_order("o9", stand_cell)[0]
    place(w, "r0", g.index(1, 8), E)
    w.set_pose("r0", w.robots["r0"].x + 1.5, w.robots["r0"].y, 0.0)
    assert not any(c.a == "r0" and c.kind == "robot-stand" for c in w.check_collisions())
    cx, cy = g.centre(stand_cell)
    w.set_pose("r0", cx, cy, math.radians(45))
    assert any(c.a == "r0" and c.kind == "robot-stand" for c in w.check_collisions())
