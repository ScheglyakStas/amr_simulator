"""Robot geometry and grid motion primitives (pure Python).

Frames: the robot origin is the drive-axle midpoint, which is also its centre of rotation (M0 probe). The body is
not centred on it: the iw.hub's footprint runs from 1.03 m behind the axle to 0.40 m ahead of it. On the grid a
robot *rests* with its geometric centre on the cell centre, so its axle sits ``-centre_offset`` (0.318 m) ahead of
the cell centre along the heading.

A turn on the spot is three phases inside one step (see :func:`turn_poses`): back up until the axle is over the cell
centre, rotate 90 degrees about it, drive forward until the geometric centre is back on the cell centre.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Headings: 0 = E (+x), 1 = N (+y), 2 = W (-x), 3 = S (-y); a left turn is h -> h + 1.
E, N, W, S = 0, 1, 2, 3
HEADING_NAMES = ("E", "N", "W", "S")
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def heading_yaw(h: int) -> float:
    return h * math.pi / 2


def turn_target(h: int, left: bool) -> int:
    return (h + 1) % 4 if left else (h - 1) % 4


@dataclass(frozen=True)
class RobotGeometry:
    """Footprint of the robot (and, optionally, its pallet) relative to the robot origin (drive axle)."""

    body_x: tuple[float, float] = (-1.0333, 0.3976)
    body_y: tuple[float, float] = (-0.329, 0.3301)
    pallet_centre_x: float = -0.2563  # lift-plate centre: the pallet rides centred on it
    pallet_size: tuple[float, float] = (1.217, 0.806)  # along, across the robot (EUR pallet, long side along X)

    @property
    def centre_offset(self) -> float:
        """Geometric centre of the body along the heading, relative to the axle (negative: behind it)."""
        return 0.5 * (self.body_x[0] + self.body_x[1])

    @property
    def pallet_x(self) -> tuple[float, float]:
        return self.pallet_centre_x - self.pallet_size[0] / 2, self.pallet_centre_x + self.pallet_size[0] / 2

    @property
    def pallet_y(self) -> tuple[float, float]:
        return -self.pallet_size[1] / 2, self.pallet_size[1] / 2

    def rectangles(self, with_pallet: bool = True) -> list[tuple[float, float, float, float]]:
        """(x0, x1, y0, y1) rectangles in the robot frame."""
        out = [(*self.body_x, *self.body_y)]
        if with_pallet:
            out.append((*self.pallet_x, *self.pallet_y))
        return out

    @property
    def sweep_radius(self) -> float:
        """Largest distance of the footprint (body and pallet) from the axle."""
        return max(math.hypot(max(abs(x0), abs(x1)), max(abs(y0), abs(y1))) for x0, x1, y0, y1 in self.rectangles())

    @classmethod
    def from_measured(cls, derived: dict, pallet_size: tuple[float, float] | None = None) -> "RobotGeometry":
        """From the ``derived`` block of config/measured.yaml."""
        kw = {"body_x": tuple(derived["footprint_x"]), "body_y": tuple(derived["footprint_y"]),
              "pallet_centre_x": derived["lift_centre_x"]}
        if pallet_size:
            kw["pallet_size"] = tuple(pallet_size)
        return cls(**kw)


def rest_axle_offset(geom: RobotGeometry, h: int) -> tuple[float, float]:
    """Offset of the axle from the cell centre when the robot rests in the cell with heading ``h``."""
    d = -geom.centre_offset
    dx, dy = DIRS[h]
    return d * dx, d * dy


def turn_poses(geom: RobotGeometry, h: int, left: bool, n_trans: int = 8, n_rot: int = 24
               ) -> list[tuple[float, float, float]]:
    """Axle poses (x, y, yaw) relative to the cell centre along the three-phase turn from heading ``h``."""
    h2 = turn_target(h, left)
    d = -geom.centre_offset
    y1, y2 = heading_yaw(h), heading_yaw(h2)
    if not left and y2 > y1:
        y2 -= 2 * math.pi
    if left and y2 < y1:
        y2 += 2 * math.pi
    poses = []
    for i in range(n_trans + 1):  # back up: axle from +d (along h) to the centre
        s = d * (1 - i / n_trans)
        poses.append((s * math.cos(y1), s * math.sin(y1), y1))
    for i in range(1, n_rot + 1):  # rotate about the centre
        poses.append((0.0, 0.0, y1 + (y2 - y1) * i / n_rot))
    for i in range(1, n_trans + 1):  # forward: axle from the centre to +d along h2
        s = d * i / n_trans
        poses.append((s * math.cos(y2), s * math.sin(y2), y2))
    return poses


def footprint_corners(rect: tuple[float, float, float, float], pose: tuple[float, float, float]
                      ) -> list[tuple[float, float]]:
    x0, x1, y0, y1 = rect
    px, py, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return [(px + c * x - s * y, py + s * x + c * y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
