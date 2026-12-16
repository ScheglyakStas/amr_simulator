"""The navigation grid: 1.5 m cells derived from a fine occupancy map (pure Python + numpy).

Rules (see the plan, "Core model"):

* A cell is **accessible** if not a single fine pixel inside it is occupied (or unknown), except within
  ``edge_tolerance`` of its edges (a rack reaching a few cm over a cell boundary must not block a whole aisle
  column). Such a cell only allows what the real geometry allows, recorded in its **motion mask**: whether the robot
  (with a carried pallet, inflated by ``turn_margin``) can rest in it lengthwise along X and along Y, and whether the
  straight moves to its east and north neighbours are clear. Next to a rack that overlaps by a few cm a robot then
  drives and stands along the rack, never facing it.
* A **turn** from heading h (left or right) is allowed in a cell if the area swept by the robot and a carried pallet
  during the three-phase turn (:func:`amr_swarm.core.geometry.turn_poses`), inflated by ``turn_margin``, contains no
  occupied pixel. The sweep reaches about 0.33 m into the neighbours behind the start and end headings, so cells next
  to racks only allow turns whose tail swings away from the rack.
* **Homes** are accessible cells of the westernmost column whose east neighbour is accessible; **offloads** the same
  on the easternmost column (west neighbour accessible). Both are ordered from the middle of the longest contiguous
  run outwards, so N robots line up centred on the wall.
* Cells that cannot be reached from the first home in (cell, heading) space are dropped.

Cells are indexed row-major, ``index = row * cols + col``; row 0 is the southmost row, col 0 the westernmost.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import DIRS, E, N, S, W, RobotGeometry, footprint_corners, rest_axle_offset, turn_poses

AXIS_X, AXIS_Y, MOVE_E, MOVE_N = 1, 2, 4, 8   # motion mask bits
ALL_MOTION = 15


# ---------------------------------------------------------------------------------------------------------- fine map
@dataclass
class FineMap:
    """Occupancy at fine resolution; ``occ[row, col]``, row 0 = lowest y. Unknown pixels count as occupied."""

    occ: np.ndarray
    origin: tuple[float, float]
    """World (x, y) of the south-west corner of pixel (0, 0)."""
    res: float

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, occ=self.occ, origin=np.array(self.origin), res=np.array(self.res))

    @classmethod
    def load(cls, path: str | Path) -> "FineMap":
        d = np.load(path)
        return cls(d["occ"].astype(bool), (float(d["origin"][0]), float(d["origin"][1])), float(d["res"]))

    @classmethod
    def from_points(cls, occupied_xy, origin: tuple[float, float], shape: tuple[int, int], res: float,
                    free_xy=None) -> "FineMap":
        """Rasterize occupied (and optionally free) cell centres. With ``free_xy``, pixels in neither list (unknown)
        are occupied; without it, every pixel not listed as occupied is free."""
        def idx(pts):
            # nearest pixel centre, not floor(): generator cell centres that sit (numerically) on pixel centres must
            # not jitter across pixel boundaries (that left whole pixel rows empty = unknown = occupied)
            pts = np.asarray(pts, dtype=float).reshape(-1, 3 if np.asarray(pts).shape[-1] == 3 else 2)
            c = np.rint((pts[:, 0] - origin[0]) / res - 0.5).astype(int)
            r = np.rint((pts[:, 1] - origin[1]) / res - 0.5).astype(int)
            ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
            return r[ok], c[ok]

        if free_xy is not None:
            occ = np.ones(shape, dtype=bool)
            if len(free_xy):
                occ[idx(free_xy)] = False
        else:
            occ = np.zeros(shape, dtype=bool)
        if len(occupied_xy):
            occ[idx(occupied_xy)] = True
        return cls(occ, origin, res)


# ---------------------------------------------------------------------------------------------------------- layout
@dataclass(frozen=True)
class GridLayout:
    """Where the coarse grid lies, and the fine-map region needed to build it (one extra cell on every side)."""

    cell_size: float
    cols: int
    rows: int
    origin: tuple[float, float]
    res: float

    @property
    def k(self) -> int:
        """Fine pixels per cell side."""
        return int(round(self.cell_size / self.res))

    @property
    def fine_origin(self) -> tuple[float, float]:
        return self.origin[0] - self.cell_size, self.origin[1] - self.cell_size

    @property
    def fine_shape(self) -> tuple[int, int]:
        return (self.rows + 2) * self.k, (self.cols + 2) * self.k


def layout_for(bounds: tuple[float, float, float, float], cell_size: float = 1.5, res: float = 0.05,
               offset: tuple[float, float] = (0.0, 0.0)) -> GridLayout:
    """Grid centred between the inner wall faces ``bounds = (west, east, south, north)`` (plus ``offset``)."""
    west, east, south, north = bounds
    k = cell_size / res
    if abs(k - round(k)) > 1e-6 or int(round(k)) % 2:
        raise ValueError(f"cell_size / res must be an even integer (got {k})")
    cols = int(math.floor((east - west) / cell_size + 1e-9))
    rows = int(math.floor((north - south) / cell_size + 1e-9))
    x0 = west + ((east - west) - cols * cell_size) / 2 + offset[0]
    y0 = south + ((north - south) - rows * cell_size) / 2 + offset[1]
    # snap to the global res lattice: Isaac's occupancy-map generator centres its cells on (j + 0.5) * res
    x0, y0 = round(x0 / res) * res, round(y0 / res) * res
    return GridLayout(cell_size, cols, rows, (round(x0, 9), round(y0, 9)), res)


# ---------------------------------------------------------------------------------------------------------- grid
@dataclass
class Grid:
    cell_size: float
    cols: int
    rows: int
    origin: tuple[float, float]
    accessible: np.ndarray          # bool [rows, cols]
    turn_mask: np.ndarray           # uint8 [rows, cols], bit 2h = left from h, bit 2h+1 = right from h
    homes: list[int] = field(default_factory=list)       # candidate home cells, in fill order
    offloads: list[int] = field(default_factory=list)    # candidate offload cells, in fill order
    dropped: list[int] = field(default_factory=list)     # free cells removed as unreachable
    start_heading: int = E
    motion: np.ndarray | None = None  # uint8 [rows, cols]: AXIS_X | AXIS_Y | MOVE_E | MOVE_N (None = all allowed)

    def __post_init__(self):
        if self.motion is None:
            self.motion = np.where(self.accessible, ALL_MOTION, 0).astype(np.uint8)

    # ---- indexing
    def index(self, col: int, row: int) -> int:
        return int(row) * self.cols + int(col)

    def colrow(self, i: int) -> tuple[int, int]:
        return i % self.cols, i // self.cols

    def centre(self, i: int) -> tuple[float, float]:
        c, r = self.colrow(i)
        return self.origin[0] + (c + 0.5) * self.cell_size, self.origin[1] + (r + 0.5) * self.cell_size

    def cell_at(self, x: float, y: float) -> int | None:
        c = int(math.floor((x - self.origin[0]) / self.cell_size))
        r = int(math.floor((y - self.origin[1]) / self.cell_size))
        if 0 <= c < self.cols and 0 <= r < self.rows:
            return self.index(c, r)
        return None

    def is_free(self, i: int) -> bool:
        c, r = self.colrow(i)
        return bool(self.accessible[r, c])

    def neighbour(self, i: int, h: int) -> int | None:
        """Accessible neighbour of cell ``i`` in direction ``h``, or None."""
        c, r = self.colrow(i)
        dc, dr = DIRS[h]
        c, r = c + dc, r + dr
        if 0 <= c < self.cols and 0 <= r < self.rows and self.accessible[r, c]:
            return self.index(c, r)
        return None

    def can_turn(self, i: int, h: int, left: bool) -> bool:
        c, r = self.colrow(i)
        return bool(self.turn_mask[r, c] >> (2 * h + (0 if left else 1)) & 1)

    def axis_ok(self, i: int, h: int) -> bool:
        """May the robot rest in cell ``i`` with heading ``h`` (lengthwise along X for E / W, along Y for N / S)?"""
        c, r = self.colrow(i)
        return bool(self.motion[r, c] & (AXIS_X if h in (E, W) else AXIS_Y))

    def move_ok(self, i: int, d: int) -> bool:
        """Is the straight move from cell ``i`` to its neighbour in direction ``d`` clear (both cells accessible,
        the robot lengthwise along d at both ends and in between)?"""
        j = self.neighbour(i, d)
        if j is None:
            return False
        a, bit = (i, MOVE_E if d == E else MOVE_N) if d in (E, N) else (j, MOVE_E if d == W else MOVE_N)
        c, r = self.colrow(a)
        return bool(self.motion[r, c] & bit)

    @property
    def n_accessible(self) -> int:
        return int(self.accessible.sum())

    @property
    def max_robots(self) -> int:
        return min(len(self.homes), len(self.offloads))

    # ---- (de)serialisation
    def to_dict(self) -> dict:
        return {"cell_size": float(self.cell_size), "cols": int(self.cols), "rows": int(self.rows),
                "origin": [float(v) for v in self.origin],
                "accessible": self.accessible.astype(int).flatten().tolist(),
                "turn_mask": self.turn_mask.astype(int).flatten().tolist(),
                "homes": [int(i) for i in self.homes], "offloads": [int(i) for i in self.offloads],
                "dropped": [int(i) for i in self.dropped], "start_heading": int(self.start_heading),
                "motion": self.motion.astype(int).flatten().tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Grid":
        rows, cols = d["rows"], d["cols"]
        motion = np.array(d["motion"], dtype=np.uint8).reshape(rows, cols) if "motion" in d else None
        return cls(d["cell_size"], cols, rows, tuple(d["origin"]),
                   np.array(d["accessible"], dtype=bool).reshape(rows, cols),
                   np.array(d["turn_mask"], dtype=np.uint8).reshape(rows, cols),
                   list(d["homes"]), list(d["offloads"]), list(d.get("dropped", [])), d.get("start_heading", E),
                   motion)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path) -> "Grid":
        return cls.from_dict(json.loads(Path(path).read_text()))


# ---------------------------------------------------------------------------------------------------------- build
def turn_masks(geom: RobotGeometry, res: float, margin: float) -> dict[tuple[int, bool], np.ndarray]:
    """Pixel offsets (j_row, j_col) swept by each turn, relative to the cell centre.

    Pixel j covers [j * res, (j + 1) * res) from the centre, so its centre is at (j + 0.5) * res.
    """
    reach = geom.sweep_radius + margin + 2 * res
    n = int(math.ceil(reach / res))
    j = np.arange(-n, n)
    xc = (j + 0.5) * res
    X, Y = np.meshgrid(xc, xc)  # [row, col] -> Y = row offset (y), X = col offset (x)
    rects = [(x0 - margin, x1 + margin, y0 - margin, y1 + margin) for x0, x1, y0, y1 in geom.rectangles()]
    out = {}
    for h in range(4):
        for left in (True, False):
            hit = np.zeros(X.shape, dtype=bool)
            for pose in turn_poses(geom, h, left):
                for rect in rects:
                    # point in convex polygon: same side of all four edges
                    corners = footprint_corners(rect, pose)
                    inside = np.ones(X.shape, dtype=bool)
                    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
                        inside &= (bx - ax) * (Y - ay) - (by - ay) * (X - ax) >= 0
                    hit |= inside
            rr, cc = np.nonzero(hit)
            out[(h, left)] = np.stack([j[rr], j[cc]], axis=1)
    return out


def _wall_cells(grid: Grid, col: int, inward: int) -> list[int]:
    """Accessible cells of column ``col`` whose neighbour towards the hall (``inward`` = E or W) is accessible,
    ordered from the middle of the longest contiguous run outwards."""
    rows = [r for r in range(grid.rows)
            if grid.accessible[r, col] and grid.move_ok(grid.index(col, r), inward)
            and grid.axis_ok(grid.index(col, r), E)]
    if not rows:
        return []
    runs, cur = [], [rows[0]]
    for r in rows[1:]:
        if r == cur[-1] + 1:
            cur.append(r)
        else:
            runs.append(cur)
            cur = [r]
    runs.append(cur)
    longest = max(runs, key=len)
    mid = 0.5 * (longest[0] + longest[-1])
    in_longest = set(longest)
    ordered = sorted(rows, key=lambda r: (r not in in_longest, abs(r - mid), r))
    return [grid.index(col, r) for r in ordered]


def reachable_states(grid: Grid, start: int, h0: int) -> set[tuple[int, int]]:
    """(cell, heading) states reachable from (start, h0) with FWD / BACK / allowed turns."""
    seen = {(start, h0)}
    q = deque(seen)
    while q:
        i, h = q.popleft()
        nxt = []
        for d in (h, (h + 2) % 4):  # forward, backward
            j = grid.neighbour(i, d)
            if j is not None and grid.move_ok(i, d) and grid.axis_ok(j, h):
                nxt.append((j, h))
        for left in (True, False):
            if grid.can_turn(i, h, left):
                nxt.append((i, (h + 1) % 4 if left else (h - 1) % 4))
        for s in nxt:
            if s not in seen:
                seen.add(s)
                q.append(s)
    return seen


def _rect_pixels(geom: RobotGeometry, res: float, margin: float, h: int, shift: float = 0.0) -> np.ndarray:
    """Pixel offsets (j_row, j_col) relative to the cell centre covered by the robot (body + carried pallet,
    inflated by ``margin``) resting in the cell with heading ``h``, moved by ``shift`` along h."""
    reach = geom.sweep_radius + abs(shift) + margin + 2 * res
    n = int(math.ceil(reach / res))
    j = np.arange(-n, n)
    xc = (j + 0.5) * res
    X, Y = np.meshgrid(xc, xc)
    dx, dy = rest_axle_offset(geom, h)
    ux, uy = DIRS[h]
    pose = (dx + ux * shift, dy + uy * shift, math.atan2(uy, ux))
    hit = np.zeros(X.shape, dtype=bool)
    for x0, x1, y0, y1 in geom.rectangles():
        corners = footprint_corners((x0 - margin, x1 + margin, y0 - margin, y1 + margin), pose)
        inside = np.ones(X.shape, dtype=bool)
        for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
            inside &= (bx - ax) * (Y - ay) - (by - ay) * (X - ax) >= 0
        hit |= inside
    rr, cc = np.nonzero(hit)
    return np.stack([j[rr], j[cc]], axis=1)


def motion_masks(geom: RobotGeometry, res: float, cell: float, margin: float) -> dict:
    """Pixel offsets for the motion mask bits: resting along X / Y, and the straight moves to the E / N neighbour
    (the robot swept from this cell's centre to the neighbour's, facing either way)."""
    def union(parts):
        return np.unique(np.concatenate(parts), axis=0)

    steps = np.arange(0.0, cell + 1e-9, res)
    return {
        AXIS_X: union([_rect_pixels(geom, res, margin, h) for h in (E, W)]),
        AXIS_Y: union([_rect_pixels(geom, res, margin, h) for h in (N, S)]),
        MOVE_E: union([_rect_pixels(geom, res, margin, E, s) for s in steps]
                      + [_rect_pixels(geom, res, margin, W, -s) for s in steps]),
        MOVE_N: union([_rect_pixels(geom, res, margin, N, s) for s in steps]
                      + [_rect_pixels(geom, res, margin, S, -s) for s in steps]),
    }


def build_grid(fine: FineMap, layout: GridLayout, geom: RobotGeometry, turn_margin: float = 0.03,
               edge_tolerance: float = 0.0) -> Grid:
    if abs(fine.res - layout.res) > 1e-9 or fine.occ.shape != layout.fine_shape:
        raise ValueError(f"fine map {fine.occ.shape}@{fine.res} does not match layout {layout.fine_shape}@{layout.res}")
    k, rows, cols = layout.k, layout.rows, layout.cols
    occ = fine.occ
    inner = occ[k:k * (rows + 1), k:k * (cols + 1)].reshape(rows, k, cols, k)
    tp = int(round(edge_tolerance / layout.res))
    if not 0 <= 2 * tp < k:
        raise ValueError(f"edge_tolerance {edge_tolerance} m out of range")
    accessible = ~inner[:, tp:k - tp, :, tp:k - tp].any(axis=(1, 3))
    H, Wd = occ.shape

    def clear(pr: int, pc: int, off: np.ndarray) -> bool:
        rr, cc = pr + off[:, 0], pc + off[:, 1]
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < Wd)
        return bool(ok.all() and not occ[rr, cc].any())

    motion = np.zeros((rows, cols), dtype=np.uint8)
    mm = motion_masks(geom, fine.res, layout.cell_size, turn_margin)
    for r in range(rows):
        for c in range(cols):
            if not accessible[r, c]:
                continue
            pr, pc = (r + 1) * k + k // 2, (c + 1) * k + k // 2  # pixel whose SW corner is the cell centre
            bits = 0
            for bit, off in mm.items():
                if bit == MOVE_E and not (c + 1 < cols and accessible[r, c + 1]):
                    continue
                if bit == MOVE_N and not (r + 1 < rows and accessible[r + 1, c]):
                    continue
                if clear(pr, pc, off):
                    bits |= bit
            motion[r, c] = bits
    accessible &= (motion & (AXIS_X | AXIS_Y)) > 0  # a cell the robot cannot even stand in is no cell

    masks = turn_masks(geom, fine.res, turn_margin)
    turn = np.zeros((rows, cols), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            if not accessible[r, c]:
                continue
            pr, pc = (r + 1) * k + k // 2, (c + 1) * k + k // 2
            bits = 0
            for (h, left), off in masks.items():
                h2 = (h + 1) % 4 if left else (h - 1) % 4
                ends_ok = all(motion[r, c] & (AXIS_X if hh in (E, W) else AXIS_Y) for hh in (h, h2))
                if ends_ok and clear(pr, pc, off):
                    bits |= 1 << (2 * h + (0 if left else 1))
            turn[r, c] = bits

    grid = Grid(float(layout.cell_size), cols, rows, (float(layout.origin[0]), float(layout.origin[1])),
                accessible, turn, motion=np.where(accessible, motion, 0).astype(np.uint8))
    homes = _wall_cells(grid, 0, E)
    if homes:
        states = reachable_states(grid, homes[0], E)
        reach = np.zeros_like(accessible)
        for i, _ in states:
            c, r = grid.colrow(i)
            reach[r, c] = True
        grid.dropped = [grid.index(c, r) for r, c in zip(*np.nonzero(accessible & ~reach))]
        grid.accessible = accessible & reach
        grid.turn_mask = np.where(grid.accessible, turn, 0).astype(np.uint8)
        grid.motion = np.where(grid.accessible, grid.motion, 0).astype(np.uint8)
    grid.homes = _wall_cells(grid, 0, E)
    grid.offloads = _wall_cells(grid, cols - 1, 2)
    return grid


# ---------------------------------------------------------------------------------------------------------- render
def write_png(path: str | Path, rgb: np.ndarray) -> None:
    """Minimal RGB PNG writer (no PIL needed). ``rgb``: uint8 [H, W, 3], row 0 at the top."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def render(grid: Grid, fine: FineMap, n_robots: int = 0, scale: int = 1) -> np.ndarray:
    """Debug image at fine resolution (north up).

    Fine obstacles black. Accessible cells: white = all 8 turns allowed, light yellow = some, orange = none.
    Blocked cells grey, dropped (unreachable) cells pink. Homes green / offloads blue (dark = used by the first
    ``n_robots``). Grid lines light grey.
    """
    k = int(round(grid.cell_size / fine.res))
    img = np.full(fine.occ.shape + (3,), 200, dtype=np.uint8)  # outside the grid: mid grey
    dropped = set(grid.dropped)
    homes_used, offl_used = set(grid.homes[:n_robots]), set(grid.offloads[:n_robots])
    for r in range(grid.rows):
        for c in range(grid.cols):
            i = grid.index(c, r)
            sl = (slice((r + 1) * k, (r + 2) * k), slice((c + 1) * k, (c + 2) * k))
            if grid.accessible[r, c]:
                m = int(grid.turn_mask[r, c])
                col = (255, 255, 255) if m == 0xFF else ((255, 245, 190) if m else (255, 190, 120))
                if i in grid.homes:
                    col = (60, 170, 60) if i in homes_used else (170, 230, 170)
                if i in grid.offloads:
                    col = (60, 100, 200) if i in offl_used else (170, 190, 240)
            elif i in dropped:
                col = (255, 170, 200)
            else:
                col = (150, 150, 150)
            img[sl] = col
    img[fine.occ] = (0, 0, 0)
    for r in range(grid.rows + 1):  # grid lines
        img[(r + 1) * k, k:(grid.cols + 1) * k] = (120, 120, 120)
    for c in range(grid.cols + 1):
        img[k:(grid.rows + 1) * k, (c + 1) * k] = (120, 120, 120)
    img = img[::-1]  # north up
    if scale > 1:
        img = img.repeat(scale, axis=0).repeat(scale, axis=1)
    return img
