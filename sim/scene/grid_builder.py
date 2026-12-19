"""Fine occupancy map of the live stage from its PhysX colliders (``isaacsim.asset.gen.omap``).

The omap generator ray-casts against the collision geometry of the *playing* stage within a height band, so this
must run after decluttering and before robots or stands are added (they would show up as obstacles).

M1 findings about the generator (Isaac Sim 6.2; 6.3 builds the identical map):
* its cells are centred on the global lattice ``(j + 0.5) * res`` regardless of the origin, so the grid layout is
  snapped to that lattice (``amr_swarm.core.grid.layout_for``) and the two pixel grids coincide;
* ``get_occupied_positions()`` / ``get_free_positions()`` silently skip some rows (10 of 1110 for the warehouse),
  so the map is read from ``get_buffer()`` instead. Buffer layout (verified against the occupied positions):
  ``buffer[row * nx + col]`` with ``y = min_y + (row + 0.5) * res`` and ``x = max_x - (col + 0.5) * res`` (x mirrored).
Pixels the generator marks unknown, or outside its bounds, count as occupied.
"""

from __future__ import annotations

import time

import numpy as np
from amr_swarm.core.grid import FineMap, GridLayout

OCCUPIED, FREE, UNKNOWN = 4.0, 5.0, 6.0


def generate_fine_map(app, layout: GridLayout, z_band: tuple[float, float],
                      seed_xy: tuple[float, float], debug_dump: str | None = None) -> tuple[FineMap, dict]:
    """``seed_xy``: a point on the open floor (the generator's origin must be free)."""
    import isaacsim.core.experimental.utils.app as app_utils
    import omni.physx
    import omni.usd
    from isaacsim.asset.gen.omap.bindings import _omap

    res = layout.res
    fx0, fy0 = layout.fine_origin
    rows, cols = layout.fine_shape
    ox = fx0 + (np.floor((seed_xy[0] - fx0) / res) + 0.5) * res  # a pixel centre near the seed
    oy = fy0 + (np.floor((seed_xy[1] - fy0) / res) + 0.5) * res
    lower = (fx0 - ox, fy0 - oy, z_band[0])
    upper = (fx0 + cols * res - ox, fy0 + rows * res - oy, z_band[1])

    app_utils.play(commit=True)
    for _ in range(5):
        app.update()
    t0 = time.time()
    gen = _omap.Generator(omni.physx.get_physx_interface(), omni.usd.get_context().get_stage_id())
    gen.update_settings(res, OCCUPIED, FREE, UNKNOWN)
    gen.set_transform((float(ox), float(oy), 0.0), lower, upper)
    gen.generate2d()
    nx, ny = (int(v) for v in tuple(gen.get_dimensions())[:2])
    buf = np.array(gen.get_buffer(), dtype=np.float32).reshape(ny, nx)
    min_b, max_b = np.array(gen.get_min_bound()), np.array(gen.get_max_bound())
    elapsed = time.time() - t0
    if debug_dump:
        np.savez_compressed(debug_dump, buffer=buf, min_b=min_b, max_b=max_b, origin=np.array([ox, oy]))
    app_utils.stop(commit=True)
    app.update()

    xs = fx0 + (np.arange(cols) + 0.5) * res
    ys = fy0 + (np.arange(rows) + 0.5) * res
    bc_f = (max_b[0] - xs) / res - 0.5
    br_f = (ys - min_b[1]) / res - 0.5
    bc, br = np.rint(bc_f).astype(int), np.rint(br_f).astype(int)
    off = float(max(np.abs(bc_f - bc).max(), np.abs(br_f - br).max()))
    vc, vr = (bc >= 0) & (bc < nx), (br >= 0) & (br < ny)
    occ = np.ones((rows, cols), dtype=bool)
    occ[np.ix_(vr, vc)] = buf[np.ix_(br[vr], bc[vc])] != FREE
    fine = FineMap(occ, (fx0, fy0), res)
    info = {"origin": [round(float(ox), 4), round(float(oy), 4)], "generator_dims": [nx, ny],
            "fine_shape": [cols, rows], "seconds": round(elapsed, 2),
            "generator_cells": {"occupied": int((buf == OCCUPIED).sum()), "free": int((buf == FREE).sum()),
                                "unknown": int((buf == UNKNOWN).sum())},
            "fine_occupied": int(occ.sum()), "max_offset_px": round(off, 4)}
    return fine, info
