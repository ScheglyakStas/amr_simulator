"""Shared fixtures: synthetic halls (fine map + grid) and the real warehouse grid if it has been built."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from amr_swarm.core.geometry import RobotGeometry
from amr_swarm.core.grid import FineMap, Grid, build_grid, layout_for

GEOM = RobotGeometry()
WS = Path(__file__).resolve().parents[1]


def make_hall(bounds=(0.0, 15.0, 0.0, 15.0), blocks=()):
    """Fine map of a hall with walls just outside ``bounds`` and axis-aligned blocks (x0, x1, y0, y1)."""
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


def make_grid(bounds=(0.0, 15.0, 0.0, 15.0), blocks=()) -> Grid:
    fine, lay = make_hall(bounds, blocks)
    return build_grid(fine, lay, GEOM)


@pytest.fixture
def open_grid() -> Grid:
    """10 x 10 cells, no obstacles inside."""
    return make_grid()


@pytest.fixture
def warehouse_grid() -> Grid:
    p = WS / "out" / "grid.json"
    if not p.exists():
        pytest.skip("out/grid.json not built (run sim/run_sim.py --grid-only)")
    return Grid.load(p)
