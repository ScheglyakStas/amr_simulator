"""2D collision checks between robots, static obstacles and stands (pure Python + numpy).

Used by the mock sim to check what the planners and executors actually do, independently of the grid model: every
robot is an oriented rectangle (body) plus, when loaded, the carried pallet; static obstacles come from the 5 cm fine
occupancy map; stands contribute their four legs and, when a pallet sits on them, the pallet.
"""

from __future__ import annotations

import math

import numpy as np

from .geometry import RobotGeometry, footprint_corners
from .grid import FineMap

Polygon = list[tuple[float, float]]


def robot_polygons(geom: RobotGeometry, pose: tuple[float, float, float], loaded: bool,
                   margin: float = 0.0) -> list[Polygon]:
    """Body (and carried pallet) of a robot whose origin (drive axle) is at ``pose`` = (x, y, yaw)."""
    out = []
    for x0, x1, y0, y1 in geom.rectangles(with_pallet=loaded):
        out.append(footprint_corners((x0 - margin, x1 + margin, y0 - margin, y1 + margin), pose))
    return out


def box(cx: float, cy: float, sx: float, sy: float, yaw: float = 0.0) -> Polygon:
    return footprint_corners((-sx / 2, sx / 2, -sy / 2, sy / 2), (cx, cy, yaw))


def _axes(p: Polygon):
    for (ax, ay), (bx, by) in zip(p, p[1:] + p[:1]):
        ex, ey = bx - ax, by - ay
        n = math.hypot(ex, ey)
        if n > 1e-12:
            yield -ey / n, ex / n


def overlap(p: Polygon, q: Polygon) -> bool:
    """Separating-axis test for two convex polygons (touching counts as no overlap)."""
    for ax, ay in list(_axes(p)) + list(_axes(q)):
        pp = [x * ax + y * ay for x, y in p]
        qq = [x * ax + y * ay for x, y in q]
        if max(pp) <= min(qq) + 1e-9 or max(qq) <= min(pp) + 1e-9:
            return False
    return True


def any_overlap(ps: list[Polygon], qs: list[Polygon]) -> bool:
    return any(overlap(p, q) for p in ps for q in qs)


def polygon_hits_map(poly: Polygon, fine: FineMap) -> bool:
    """Does any occupied fine pixel centre lie inside the convex polygon?"""
    xs = [x for x, _ in poly]
    ys = [y for _, y in poly]
    c0 = max(int(math.floor((min(xs) - fine.origin[0]) / fine.res)), 0)
    c1 = min(int(math.ceil((max(xs) - fine.origin[0]) / fine.res)), fine.occ.shape[1])
    r0 = max(int(math.floor((min(ys) - fine.origin[1]) / fine.res)), 0)
    r1 = min(int(math.ceil((max(ys) - fine.origin[1]) / fine.res)), fine.occ.shape[0])
    if c0 >= c1 or r0 >= r1:
        return True  # outside the map
    sub = fine.occ[r0:r1, c0:c1]
    if not sub.any():
        return False
    X, Y = np.meshgrid(fine.origin[0] + (np.arange(c0, c1) + 0.5) * fine.res,
                       fine.origin[1] + (np.arange(r0, r1) + 0.5) * fine.res)
    inside = np.ones(X.shape, dtype=bool)
    for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]):
        inside &= (bx - ax) * (Y - ay) - (by - ay) * (X - ax) > 0
    return bool((inside & sub).any())


def stand_polygons(cx: float, cy: float, leg_x: float, leg_y: float, leg_size: float,
                   yaw: float = 0.0) -> list[Polygon]:
    """The four posts of a stand centred on (cx, cy); its long axis (posts at +-leg_x) along ``yaw``."""
    c, s = math.cos(yaw), math.sin(yaw)
    return [box(cx + c * sx * leg_x - s * sy * leg_y, cy + s * sx * leg_x + c * sy * leg_y, leg_size, leg_size, yaw)
            for sx in (-1, 1) for sy in (-1, 1)]


def pallet_polygon(cx: float, cy: float, size: tuple[float, float], yaw: float = 0.0) -> Polygon:
    return box(cx, cy, size[0], size[1], yaw)


def occupied_cells(grid, geom: RobotGeometry, pose: tuple[float, float, float], loaded: bool = False,
                   margin: float = 0.02) -> list[int]:
    """Accessible grid cells that the robot's body (and carried pallet) overlaps at ``pose``, inflated by ``margin``:
    a robot that stopped for good (killed) between cells blocks all of them."""
    polys = robot_polygons(geom, pose, loaded, margin)
    xs = [x for p in polys for x, _ in p]
    ys = [y for p in polys for _, y in p]
    cs = grid.cell_size
    ox, oy = grid.origin
    c0, c1 = int(math.floor((min(xs) - ox) / cs)), int(math.floor((max(xs) - ox) / cs))
    r0, r1 = int(math.floor((min(ys) - oy) / cs)), int(math.floor((max(ys) - oy) / cs))
    out = []
    for r in range(max(r0, 0), min(r1, grid.rows - 1) + 1):
        for c in range(max(c0, 0), min(c1, grid.cols - 1) + 1):
            if not grid.accessible[r, c]:
                continue
            cell = box(ox + (c + 0.5) * cs, oy + (r + 0.5) * cs, cs, cs)
            if any(overlap(p, cell) for p in polys):
                out.append(grid.index(c, r))
    return out
