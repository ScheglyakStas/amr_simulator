"""Load ``full_warehouse.usd`` under /World/Warehouse and remove the ground clutter.

Clutter = the forklift plus every referenced prop of a clutter family (config ``warehouse.clutter_families``) that
rests on the floor outside the rack footprints. Rack contents stay: they sit in cells the grid blocks anyway. In
the stock asset this is the spill scene in aisle 5 (cones, pushcart, wet-floor signs, bucket, barrels, boxes) and the
forklift parked in front of the racks; the open floor south of the racks is already empty (M0 inventory).

Props are deactivated (``SetActive(False)``), not hidden: Kit's renderer and PhysX both drop deactivated prims.
"""

from __future__ import annotations

from dataclasses import dataclass

WAREHOUSE_ROOT = "/World/Warehouse"


@dataclass
class DeclutterReport:
    removed: list[tuple[str, str]]   # (prim path, asset family)
    rack_rows: list[tuple[float, float, float, float]]

    def summary(self) -> str:
        fam: dict[str, int] = {}
        for _, f in self.removed:
            fam[f] = fam.get(f, 0) + 1
        return f"removed {len(self.removed)} props: " + ", ".join(f"{k} x{v}" for k, v in sorted(fam.items()))


def load(stage, asset_url: str, root: str = WAREHOUSE_ROOT):
    prim = stage.DefinePrim(root, "Xform")
    prim.GetReferences().AddReference(asset_url)
    return prim


def _first_reference(prim) -> str | None:
    for spec in prim.GetPrimStack():
        for ref in spec.referenceList.GetAddedOrExplicitItems():
            return ref.assetPath
        for pl in spec.payloadList.GetAddedOrExplicitItems():
            return pl.assetPath
    return None


def _referenced_props(stage, root: str):
    """(prim, referenced file name) for every top-most referenced prim below ``root``."""
    from pxr import Usd

    root_prim = stage.GetPrimAtPath(root)
    it = iter(Usd.PrimRange(root_prim))
    for prim in it:
        if prim == root_prim:
            continue
        ref = _first_reference(prim)
        if ref is None:
            continue
        it.PruneChildren()
        yield prim, ref.rsplit("/", 1)[-1]


def rack_rows(stage, root: str = WAREHOUSE_ROOT, gap: float = 1.0) -> list[tuple[float, float, float, float]]:
    """(x0, x1, y0, y1) of every rack row, merged from the ``SM_RackFrame`` bounding boxes (frames within ``gap`` in
    x belong to one row)."""
    from pxr import Usd, UsdGeom

    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    boxes = []
    for prim, name in _referenced_props(stage, root):
        if name.startswith("SM_RackFrame"):
            b = bc.ComputeWorldBound(prim).ComputeAlignedRange()
            if not b.IsEmpty():
                boxes.append((b.GetMin()[0], b.GetMax()[0], b.GetMin()[1], b.GetMax()[1]))
    boxes.sort()
    rows: list[list[float]] = []
    for x0, x1, y0, y1 in boxes:
        if rows and x0 - rows[-1][1] < gap:
            r = rows[-1]
            r[0], r[1], r[2], r[3] = min(r[0], x0), max(r[1], x1), min(r[2], y0), max(r[3], y1)
        else:
            rows.append([x0, x1, y0, y1])
    return [tuple(r) for r in rows]


def declutter(stage, families: list[str], max_bottom: float, root: str = WAREHOUSE_ROOT,
              rack_margin: float = 0.2) -> DeclutterReport:
    from pxr import Usd, UsdGeom

    racks = rack_rows(stage, root)
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])

    def in_rack(cx: float, cy: float) -> bool:
        return any(x0 - rack_margin < cx < x1 + rack_margin and y0 - rack_margin < cy < y1 + rack_margin
                   for x0, x1, y0, y1 in racks)

    removed = []
    for prim, name in list(_referenced_props(stage, root)):
        fam = next((f for f in families if name.lower().startswith(f.lower()) or
                    (f == "forklift" and "forklift" in name.lower())), None)
        if fam is None:
            continue
        b = bc.ComputeWorldBound(prim).ComputeAlignedRange()
        if b.IsEmpty() or b.GetMin()[2] > max_bottom:
            continue
        cx, cy = 0.5 * (b.GetMin()[0] + b.GetMax()[0]), 0.5 * (b.GetMin()[1] + b.GetMax()[1])
        if fam != "forklift" and in_rack(cx, cy):
            continue
        prim.SetActive(False)
        removed.append((str(prim.GetPath()), fam))
    return DeclutterReport(removed, racks)
