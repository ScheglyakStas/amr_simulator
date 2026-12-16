"""M0 probe: measure the assets the demo depends on and record the results in config/measured.yaml.

Run with Isaac Sim's Python (headless):

    ~/isaacsim/python.sh sim/tools/probe_assets.py --phase usd       # static USD inspection
    ~/isaacsim/python.sh sim/tools/probe_assets.py --phase physics   # lift stroke, odometry frame
    ~/isaacsim/python.sh sim/tools/probe_assets.py --phase ros       # rclpy / interfaces inside Kit

Each phase merges its results into config/measured.yaml under its own key and prints a summary.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "config" / "measured.yaml"

ROBOT_CANDIDATES = {
    "robots": "/Isaac/Robots/Idealworks/iwhub/iw_hub.usd",
    "multiphysics": "/Isaac/Robots_Multiphysics/Idealworks/iwhub/iw_hub/iw_hub.usda",
}
PALLETS = {
    "SM_PaletteA_01": "/Isaac/Environments/Simple_Warehouse/Props/SM_PaletteA_01.usd",
    "SM_PaletteA_02": "/Isaac/Environments/Simple_Warehouse/Props/SM_PaletteA_02.usd",
}
WAREHOUSE = "/Isaac/Environments/Simple_Warehouse/full_warehouse.usd"

parser = argparse.ArgumentParser()
parser.add_argument("--phase", choices=["usd", "physics", "ros"], required=True)
parser.add_argument("--robot", choices=list(ROBOT_CANDIDATES), default=None,
                    help="physics phase: which iw_hub asset to test (default: the one chosen in the usd phase)")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import omni.usd  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

ASSETS = get_assets_root_path()


# ---------------------------------------------------------------------------------------------------------- helpers
def load_yaml() -> dict:
    if not OUT.exists():
        return {}
    try:
        import yaml
        return yaml.safe_load(OUT.read_text()) or {}
    except ImportError:
        return json.loads(OUT.read_text())


def _plain(v):
    """numpy scalars / arrays and other non-YAML types -> plain Python."""
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return str(v)


def save_yaml(data: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(json.dumps(data, default=_plain))
    header = "# Written by sim/tools/probe_assets.py (M0). Do not edit by hand; re-run the probe instead.\n"
    try:
        import yaml
        OUT.write_text(header + yaml.safe_dump(data, sort_keys=False, default_flow_style=None))
    except ImportError:  # JSON is valid YAML
        OUT.write_text(header + json.dumps(data, indent=2))


def r(v, n=4):
    if isinstance(v, (list, tuple)):
        return [r(x, n) for x in v]
    return None if v is None else round(float(v), n)


def bbox(prim) -> dict | None:
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
    rng = bc.ComputeWorldBound(prim).ComputeAlignedRange()
    if rng.IsEmpty():
        return None
    lo, hi = rng.GetMin(), rng.GetMax()
    return {"min": r(list(lo)), "max": r(list(hi)), "size": r([hi[i] - lo[i] for i in range(3)])}


def open_stage(path: str):
    ctx = omni.usd.get_context()
    ok = ctx.open_stage(ASSETS + path)
    for _ in range(3):
        app.update()
    from isaacsim.core.experimental.utils.stage import is_stage_loading
    while is_stage_loading():
        app.update()
    if not ok:
        raise RuntimeError(f"could not open {path}")
    return ctx.get_stage()


def attr(prim, name):
    a = prim.GetAttribute(name)
    return a.Get() if a and a.HasAuthoredValue() else None


# ---------------------------------------------------------------------------------------------------------- usd phase
def inspect_robot(path: str) -> dict:
    stage = open_stage(path)
    default = stage.GetDefaultPrim()
    out = {"asset": path, "default_prim": str(default.GetPath()) if default else None,
           "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage), "up_axis": UsdGeom.GetStageUpAxis(stage)}
    out["bbox"] = bbox(default or stage.GetPseudoRoot())
    joints, bodies, roots = [], [], []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            roots.append(str(prim.GetPath()))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            mass = attr(prim, "physics:mass")
            bodies.append({"path": str(prim.GetPath()), "mass": r(mass), "bbox": bbox(prim)})
        if prim.IsA(UsdPhysics.Joint):
            j = {"name": prim.GetName(), "path": str(prim.GetPath()), "type": prim.GetTypeName()}
            jj = UsdPhysics.Joint(prim)
            b0, b1 = jj.GetBody0Rel().GetTargets(), jj.GetBody1Rel().GetTargets()
            j["body0"] = str(b0[0]) if b0 else None
            j["body1"] = str(b1[0]) if b1 else None
            for k in ("physics:axis", "physics:lowerLimit", "physics:upperLimit"):
                v = attr(prim, k)
                if v is not None:
                    j[k.split(":")[1]] = v if isinstance(v, str) else r(v)
            for kind in ("linear", "angular"):
                if prim.HasAPI(UsdPhysics.DriveAPI, kind):
                    d = UsdPhysics.DriveAPI(prim, kind)
                    j[f"drive_{kind}"] = {"stiffness": r(d.GetStiffnessAttr().Get()),
                                          "damping": r(d.GetDampingAttr().Get()),
                                          "max_force": r(d.GetMaxForceAttr().Get()),
                                          "target_position": r(d.GetTargetPositionAttr().Get()),
                                          "type": d.GetTypeAttr().Get()}
            joints.append(j)
    out["articulation_roots"] = roots
    out["joints"] = joints
    out["rigid_bodies"] = bodies
    # anything with "lift" in its path: candidate lift link / joint
    out["lift_prims"] = [str(p.GetPath()) for p in stage.Traverse() if "lift" in p.GetName().lower()][:20]
    return out


def inspect_pallet(path: str) -> dict:
    stage = open_stage(path)
    default = stage.GetDefaultPrim() or stage.GetPseudoRoot()
    coll = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    rb = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    meshes = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    return {"asset": path, "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage), "bbox": bbox(default),
            "colliders": coll[:10], "rigid_bodies": rb, "meshes": meshes[:10]}


def first_reference(prim) -> str | None:
    for spec in prim.GetPrimStack():
        for ref in spec.referenceList.GetAddedOrExplicitItems():
            return ref.assetPath
        for pl in spec.payloadList.GetAddedOrExplicitItems():
            return pl.assetPath
    return None


INVENTORY = ROOT / "config" / "warehouse_inventory.json"


def family(name: str) -> str:
    """Asset family of a referenced file name: 'SM_CardBoxA_01_1487.usd' -> 'SM_CardBoxA'."""
    import re
    stem = name.rsplit(".", 1)[0]
    stem = re.sub(r"(_\d+)+$", "", stem)        # trailing instance numbers
    stem = re.sub(r"_?[0-9]+[Xx]?[0-9]*M?$", "", stem) if stem.startswith("SM_Wall") else stem
    return re.sub(r"_[A-Z]?_?0\d$", "", stem)   # variant suffixes like _A_01 / _01


def inspect_warehouse() -> dict:
    """Summary for measured.yaml; the full prop inventory (world bboxes) goes to config/warehouse_inventory.json."""
    stage = open_stage(WAREHOUSE)
    root = stage.GetDefaultPrim() or stage.GetPseudoRoot()
    out = {"asset": WAREHOUSE, "default_prim": str(root.GetPath()),
           "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage), "bbox": bbox(root)}
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    xc = UsdGeom.XformCache()
    # colliders over the full composed stage (instance proxies included)
    n_coll = n_coll_mesh = 0
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            n_coll += 1
            n_coll_mesh += prim.IsA(UsdGeom.Mesh)
    out["collision_api_prims"] = n_coll
    out["collision_api_meshes"] = n_coll_mesh
    items = []
    it = iter(Usd.PrimRange(root))
    for prim in it:
        if prim == root:
            continue
        ref = first_reference(prim)
        if ref is None:
            continue
        it.PruneChildren()
        box = bc.ComputeWorldBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            continue
        name = ref.rsplit("/", 1)[-1]
        t = xc.GetLocalToWorldTransform(prim).ExtractTranslation()
        has_coll = any(p.HasAPI(UsdPhysics.CollisionAPI)
                       for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
        items.append({"path": str(prim.GetPath()), "ref": ref, "family": family(name), "origin": r(list(t), 3),
                      "min": r(list(box.GetMin()), 3), "max": r(list(box.GetMax()), 3), "collider": has_coll,
                      "active": prim.IsActive()})
    INVENTORY.write_text(json.dumps(items, indent=0))
    fam = {}
    for i in items:
        f = fam.setdefault(i["family"], {"n": 0, "collider": 0, "zmin": 1e9, "zmax": -1e9})
        f["n"] += 1
        f["collider"] += i["collider"]
        f["zmin"] = min(f["zmin"], i["min"][2])
        f["zmax"] = max(f["zmax"], i["max"][2])
    out["families"] = {k: v for k, v in sorted(fam.items())}
    out["forklifts"] = [i for i in items if "forklift" in i["ref"].lower() or "forklift" in i["path"].lower()]
    out["inventory_file"] = str(INVENTORY.relative_to(ROOT))
    out["n_referenced_props"] = len(items)
    return out


def phase_usd() -> dict:
    res = {"robots": {}, "pallets": {}}
    for key, path in ROBOT_CANDIDATES.items():
        try:
            res["robots"][key] = inspect_robot(path)
        except Exception as e:  # keep probing the others
            res["robots"][key] = {"asset": path, "error": repr(e)}
    for key, path in PALLETS.items():
        try:
            res["pallets"][key] = inspect_pallet(path)
        except Exception as e:
            res["pallets"][key] = {"asset": path, "error": repr(e)}
    res["warehouse"] = inspect_warehouse()
    return res


# ---------------------------------------------------------------------------------------------------------- main
if __name__ == "__main__":
    data = load_yaml()
    try:
        if args.phase == "usd":
            data["usd"] = phase_usd()
        elif args.phase == "physics":
            from probe_physics import phase_physics  # noqa: E402  (sibling module, added after the usd phase)
            key = args.robot or data.get("chosen_robot", "robots")
            data["physics"] = phase_physics(app, ASSETS, ROBOT_CANDIDATES[key])
        elif args.phase == "ros":
            from probe_ros import phase_ros  # noqa: E402
            data["ros"] = phase_ros()
        save_yaml(data)
        print("PROBE_RESULT_BEGIN")
        print(json.dumps(data.get(args.phase), indent=1, default=str))
        print("PROBE_RESULT_END")
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        app.close()
