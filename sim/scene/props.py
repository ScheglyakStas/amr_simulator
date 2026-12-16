"""Pallet stands (static colliders) and pallets.

A stand fills one grid cell: four legs at the cell corners and two rails along X that carry the pallet's outer bottom
boards. The rails' undersides stay above the robot's top (lift down: 0.230 m), so a robot runs in beneath them; they
sit outside the lift plate (|y| > 0.33 m), so raising the lift (0.270 m) takes the pallet off them. The robot must
enter and leave along X and never turn inside a stand (its 1.085 m turn sweep would hit the legs).
"""

from __future__ import annotations

import math

STANDS_ROOT = "/World/Stands"
LOOKS_ROOT = "/World/Looks"

STAND_COLOR = (0.95, 0.65, 0.05)
OFFLOAD_COLOR = (0.15, 0.35, 0.85)


def material(stage, name: str, color, roughness: float = 0.5, metallic: float = 0.3, emissive: float = 0.0):
    from pxr import Gf, Sdf, UsdShade

    path = f"{LOOKS_ROOT}/{name}"
    mat = UsdShade.Material.Get(stage, path)
    if mat:
        return mat
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    if emissive > 0:  # glows a little: keeps saturated colours under the bright warehouse lights
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(emissive * c for c in color)))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _box(stage, path: str, center, size, mat, collide: bool = True):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def make_stand(stage, name: str, x: float, y: float, cfg: dict, color=STAND_COLOR, yaw: float = 0.0) -> str:
    """Stand centred on (x, y): four posts at (+-leg_x, +-leg_y) and two rails along X between them (from
    |y| = rail_inner out to the posts), tops at
    ``height``. ``cfg`` is the ``stand`` block of config/demo.yaml. Returns the prim path."""
    from pxr import Gf, UsdGeom

    path = f"{STANDS_ROOT}/{name}"
    root = UsdGeom.Xform.Define(stage, path)
    root.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.0))
    root.AddRotateZOp().Set(math.degrees(yaw))  # long axis (posts at +-leg_x) along yaw
    mat = material(stage, "stand_" + "_".join(f"{int(c * 100)}" for c in color), color)
    h, lx, ly, ls = cfg["height"], cfg["leg_x"], cfg["leg_y"], cfg["leg_size"]
    ri, rt = cfg["rail_inner"], cfg["rail_thickness"]
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        _box(stage, f"{path}/leg{i}", (sx * lx, sy * ly, (h - rt) / 2), (ls, ls, h - rt), mat)
    for i, sy in enumerate((-1, 1)):
        _box(stage, f"{path}/rail{i}", (0.0, sy * (ri + ly) / 2, h - rt / 2), (2 * lx + ls, ly - ri, rt), mat)
    return path


def make_grid_overlay(stage, grid, robot_colors: list, z: float = 0.006) -> str:
    """The navigation grid drawn on the floor (``--show-grid``): every edge of an accessible cell as a thin light
    line, the home and offload cells of each robot outlined in its colour. Visual only."""
    from pxr import Gf, UsdGeom, Vt

    root = "/World/GridOverlay"
    UsdGeom.Xform.Define(stage, root)
    cs, (ox, oy) = grid.cell_size, grid.origin
    edges = set()
    for r in range(grid.rows):
        for c in range(grid.cols):
            if not grid.accessible[r, c]:
                continue
            edges.update({("h", c, r), ("h", c, r + 1), ("v", c, r), ("v", c + 1, r)})
    pts, counts = [], []
    for kind, c, r in sorted(edges):
        x0, y0 = ox + c * cs, oy + r * cs
        pts += [Gf.Vec3f(x0, y0, z), Gf.Vec3f(x0 + cs, y0, z) if kind == "h" else Gf.Vec3f(x0, y0 + cs, z)]
        counts.append(2)

    def curves(path: str, points, n, color, width: float) -> None:
        cv = UsdGeom.BasisCurves.Define(stage, path)
        cv.CreateTypeAttr(UsdGeom.Tokens.linear)
        cv.CreatePointsAttr(Vt.Vec3fArray(points))
        cv.CreateCurveVertexCountsAttr(Vt.IntArray(n))
        cv.CreateWidthsAttr(Vt.FloatArray([width] * len(points)))
        cv.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
        cv.CreateDisplayColorPrimvar().Set(Vt.Vec3fArray([Gf.Vec3f(*color)]))

    curves(f"{root}/lines", pts, counts, (0.85, 0.85, 0.85), 0.02)
    for i, col in enumerate(robot_colors):
        for kind, cell in (("home", grid.homes[i]), ("offload", grid.offloads[i])):
            cx, cy = grid.centre(cell)
            h = 0.5 * cs - 0.06
            sq = [Gf.Vec3f(cx - h, cy - h, z + 0.002), Gf.Vec3f(cx + h, cy - h, z + 0.002),
                  Gf.Vec3f(cx + h, cy + h, z + 0.002), Gf.Vec3f(cx - h, cy + h, z + 0.002),
                  Gf.Vec3f(cx - h, cy - h, z + 0.002)]
            curves(f"{root}/{kind}_{i}", sq, [5], col, 0.05)
    return root
