"""Order spawn rules (no ROS)."""

import random

from conftest import make_grid

from amr_swarm.core.spawn import candidates, connected_with, near_cells, pick_cell


def test_rules_and_connectivity():
    # 10 x 10 hall with a wall at column 5 (x 7.5..9.0) leaving a one-cell gap in row 5
    g = make_grid(blocks=[(7.6, 8.9, 0.0, 7.4), (7.6, 8.9, 9.1, 15.0)])
    gap = g.index(5, 5)
    assert g.is_free(gap) and not g.is_free(g.index(5, 3))
    private = {g.homes[0], g.offloads[0]}
    # a stand in the only gap would cut the warehouse in two
    assert not connected_with(g, {gap}, private)
    assert connected_with(g, {g.index(2, 2)}, private)
    busy = {g.index(3, 3)}
    cand = candidates(g, private, set(), busy)
    assert g.index(3, 3) not in cand and g.homes[0] not in cand and g.offloads[0] not in cand
    rng = random.Random(0)
    for _ in range(30):
        c = pick_cell(g, rng, private, set(), busy)
        assert c is not None and c != gap


def test_stand_needs_y_entry():
    g = make_grid()
    private = set()
    s = g.index(4, 4)
    # order stands lie along Y: boxed in N and S by other stands there is no way in
    assert not connected_with(g, {s, g.index(4, 3), g.index(4, 5)}, private)
    assert connected_with(g, {s, g.index(3, 4), g.index(5, 4)}, private)


def test_no_orders_near_start_cells():
    g = make_grid()
    start = g.homes[0]
    c0, r0 = g.colrow(start)
    keep = near_cells(g, [start], 4)
    assert all(max(abs(g.colrow(i)[0] - c0), abs(g.colrow(i)[1] - r0)) <= 4 for i in keep)
    assert g.index(min(c0 + 4, g.cols - 1), r0) in keep and len(keep) == len(set(keep))
    rng = random.Random(1)
    private = set(g.homes) | set(g.offloads)
    for _ in range(40):
        c = pick_cell(g, rng, private, set(), set(), keep_out=keep)
        assert c is not None and c not in keep
