"""Grid construction on synthetic fine maps (no Isaac Sim, no ROS)."""

import numpy as np
import pytest

from amr_swarm.core.geometry import E, N, S, W, RobotGeometry
from amr_swarm.core.grid import FineMap, build_grid, layout_for, render

GEOM = RobotGeometry()


def hall(bounds=(0.0, 15.0, 0.0, 15.0), blocks=()):
    """Fine map of an empty hall with walls just outside ``bounds`` and axis-aligned blocks (x0, x1, y0, y1)."""
    lay = layout_for(bounds)
    rows, cols = lay.fine_shape
    ox, oy = lay.fine_origin
    xs = ox + (np.arange(cols) + 0.5) * lay.res
    ys = oy + (np.arange(rows) + 0.5) * lay.res
    west, east, south, north = bounds
    occ = (xs[None, :] < west) | (xs[None, :] > east) | (ys[:, None] < south) | (ys[:, None] > north)
    for x0, x1, y0, y1 in blocks:
        occ |= ((xs[None, :] >= x0) & (xs[None, :] <= x1)) & ((ys[:, None] >= y0) & (ys[:, None] <= y1))
    return FineMap(occ, lay.fine_origin, lay.res), lay


def test_open_hall_all_accessible_and_turnable():
    fine, lay = hall()
    g = build_grid(fine, lay, GEOM)
    assert (g.cols, g.rows) == (10, 10)
    assert g.accessible.all()
    # walls are flush with the cell edges, so cells next to a wall lose the turns that swing the tail into it
    assert g.turn_mask[5, 5] == 0xFF
    assert len(g.homes) == 10 and len(g.offloads) == 10
    assert all(g.colrow(i)[0] == 0 for i in g.homes)
    assert all(g.colrow(i)[0] == 9 for i in g.offloads)


def test_partial_occupancy_blocks_cell():
    # a 10 cm post just inside cell (4, 4) (cells span [6.0, 7.5) on both axes)
    fine, lay = hall(blocks=[(7.35, 7.45, 7.35, 7.45)])
    g = build_grid(fine, lay, GEOM)
    assert not g.accessible[4, 4]
    assert g.accessible[4, 5] and g.accessible[5, 4]


def test_turn_next_to_wall_swings_tail_away():
    # wall flush with the west edge of column 0: the tail of a robot turning in column 0 reaches ~0.33 m west
    fine, lay = hall()
    g = build_grid(fine, lay, GEOM)
    i = g.index(0, 5)
    # heading E -> N (left): the tail swings from W to S; W is the wall -> forbidden
    assert not g.can_turn(i, E, left=True)
    # heading N -> W (left): the tail swings from S to E, away from the wall -> allowed
    assert g.can_turn(i, N, left=True)
    # heading S -> E (left): tail from N to W -> forbidden
    assert not g.can_turn(i, S, left=True)
    # interior cell: everything allowed
    assert g.turn_mask[5, 5] == 0xFF


def test_single_width_corridor_has_no_turns_and_stays_reachable():
    # two blocks leave a 1-cell corridor (column 4: x in [6.0, 7.5]) between rows 3..6
    fine, lay = hall(blocks=[(0.0, 5.99, 4.5, 10.5), (7.51, 15.0, 4.5, 10.5)])
    g = build_grid(fine, lay, GEOM)
    for r in range(4, 6):
        i = g.index(4, r)
        assert g.accessible[r, 4]
        assert g.turn_mask[r, 4] == 0, f"row {r}"
    assert g.accessible[8, 4]  # reachable by driving straight through


def test_unreachable_pocket_is_dropped():
    # a closed box around cell (7, 7) (x, y in [10.5, 12.0]) with 5 cm walls just outside the cell
    walls = [(10.4, 10.45, 10.4, 12.1), (12.05, 12.1, 10.4, 12.1), (10.4, 12.1, 10.4, 10.45), (10.4, 12.1, 12.05, 12.1)]
    fine, lay = hall(blocks=walls)
    g = build_grid(fine, lay, GEOM)
    assert g.index(7, 7) in g.dropped
    assert not g.accessible[7, 7]


def test_roundtrip_and_render(tmp_path):
    fine, lay = hall()
    g = build_grid(fine, lay, GEOM)
    p = tmp_path / "g.json"
    g.save(p)
    g2 = type(g).load(p)
    assert (g2.accessible == g.accessible).all() and (g2.turn_mask == g.turn_mask).all()
    img = render(g, fine, n_robots=3)
    assert img.shape[2] == 3 and img.dtype == np.uint8


def test_bad_cell_size():
    with pytest.raises(ValueError):
        layout_for((0, 10, 0, 10), cell_size=1.55, res=0.05)


def test_layout_snaps_to_res_lattice():
    # the warehouse walls: centred origin would be x0 = -25.435; Isaac's omap centres cells on (j + 0.5) * res,
    # so the layout must start on a multiple of res for the pixel grids to coincide
    lay = layout_for((-26.13, 5.26, -23.2, 30.4), 1.5, 0.05)
    assert (lay.cols, lay.rows) == (20, 35)
    for v in (*lay.origin, *lay.fine_origin):
        assert abs(v / 0.05 - round(v / 0.05)) < 1e-6, v


def test_edge_tolerance_keeps_aisle_cell_with_restricted_headings():
    """A block reaching 12 cm into a column (like goods sticking out of a rack) blocks the whole column without a
    tolerance; with one, the column stays accessible but only lengthwise along the block (N/S), never facing it."""
    from amr_swarm.core.actions import Act, Navigator, State
    from amr_swarm.core.geometry import E, N
    from amr_swarm.core.grid import AXIS_X, AXIS_Y, build_grid
    from conftest import GEOM, make_hall

    # cells are 1.5 m from x = 0; the block covers x in [6.0, 7.62]: column 4 fully, 12 cm of column 5
    fine, lay = make_hall(blocks=[(6.0, 7.62, 4.5, 10.5)])
    strict = build_grid(fine, lay, GEOM)
    tol = build_grid(fine, lay, GEOM, edge_tolerance=0.20)
    c = tol.index(5, 5)
    assert not strict.is_free(c)
    assert tol.is_free(c)
    assert tol.motion[5, 5] & AXIS_Y and not tol.motion[5, 5] & AXIS_X
    nav = Navigator(tol)
    # along the block: N/S moves in and out of the restricted cell work
    assert nav.apply(State(tol.index(5, 4), N), Act.FWD) == State(c, N)
    # facing the block: no state there with an E/W heading is reachable (no moves in along X, no turns to E/W)
    assert nav.apply(State(tol.index(6, 5), 2), Act.FWD) is None   # heading W from the east neighbour
    assert not any(n.h in (E, 2) for _, n in nav.successors(State(c, N)))
