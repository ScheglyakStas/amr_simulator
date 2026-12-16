"""Render the iw.hub model once, for the fleet monitor's robot list: assets/iwhub.png (transparent background,
cropped to the robot).

    ~/isaacsim/python.sh sim/tools/render_robot.py
"""

from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 1280, "height": 720, "renderer": "RaytracedLighting"})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.utils.stage import is_stage_loading  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, UsdGeom, UsdLux  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets" / "iwhub.png"
RAW = ROOT / "out" / "iwhub_raw.png"

settings = carb.settings.get_settings()
settings.set("/rtx/post/backgroundZeroAlpha/enabled", True)   # transparent background in the capture
settings.set("/rtx/post/backgroundZeroAlpha/outputAlphaInComposite", True)
settings.set("/persistent/app/viewport/displayOptions", 0)   # no grid, axes or HUD in the capture
settings.set("/app/viewport/grid/enabled", False)

ctx = omni.usd.get_context()
ctx.new_stage()
app.update()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
robot = stage.DefinePrim("/World/iwhub", "Xform")
robot.GetReferences().AddReference(get_assets_root_path() + "/Isaac/Robots/Idealworks/iwhub/iw_hub.usd")
dome = UsdLux.DomeLight.Define(stage, "/World/dome")
dome.CreateIntensityAttr(900.0)
sun = UsdLux.DistantLight.Define(stage, "/World/sun")
sun.CreateIntensityAttr(2500.0)
sun.AddRotateXYZOp().Set(Gf.Vec3f(-40.0, 25.0, 0.0))
for _ in range(5):
    app.update()
while is_stage_loading():
    app.update()
import time  # noqa: E402
t_end = time.time() + 120  # the hosted asset: wait until its geometry is there
while time.time() < t_end:
    app.update()
    rng = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(robot).GetRange()
    if not rng.IsEmpty() and rng.GetSize()[0] > 1.0:
        print(f"[render_robot] robot loaded, bbox {rng}")
        break

# three-quarter view from the front left (the robot faces +x; its body runs from x -1.03 to +0.40)
cam = UsdGeom.Camera.Define(stage, "/World/cam")
cam.CreateFocalLengthAttr(35.0)
eye, target = Gf.Vec3d(2.45, -2.75, 1.75), Gf.Vec3d(-0.33, 0.0, 0.08)
xf = UsdGeom.Xformable(cam)
xf.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
vp = get_active_viewport()
vp.camera_path = "/World/cam"
for _ in range(120):  # let the path tracer / textures settle
    app.update()
RAW.parent.mkdir(parents=True, exist_ok=True)
RAW.unlink(missing_ok=True)
capture_viewport_to_file(vp, file_path=str(RAW))
for _ in range(600):  # the capture is written asynchronously
    app.update()
    if RAW.exists() and RAW.stat().st_size > 0:
        for _ in range(10):
            app.update()
        break

img = Image.open(RAW).convert("RGBA")
a = np.array(img)
mask = a[:, :, 3] > 8
if mask.all():
    # no alpha from the renderer: key out the uniform background (flood fill from the borders, colour tolerance)
    from collections import deque
    rgb = a[:, :, :3].astype(int)
    h, w = mask.shape
    bg = np.median(np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]), axis=0)
    close = np.abs(rgb - bg).max(axis=2) <= 14
    seen = np.zeros_like(close)
    q = deque((y, x) for y in range(h) for x in (0, w - 1) if close[y, x])
    q.extend((y, x) for x in range(w) for y in (0, h - 1) if close[y, x])
    for y, x in q:
        seen[y, x] = True
    while q:
        y, x = q.popleft()
        for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= yy < h and 0 <= xx < w and close[yy, xx] and not seen[yy, xx]:
                seen[yy, xx] = True
                q.append((yy, xx))
    a[:, :, 3] = np.where(seen, 0, 255).astype(np.uint8)
    mask = ~seen
    img = Image.fromarray(a, "RGBA")
    print(f"[render_robot] background keyed out (colour {bg.astype(int).tolist()})")
if mask.any() and not mask.all():
    ys, xs = np.where(mask)
    pad = 6
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, a.shape[1]), min(ys.max() + pad, a.shape[0]))
    img = img.crop(box)
    print(f"[render_robot] cropped to {img.size}")
OUT.parent.mkdir(parents=True, exist_ok=True)
img.save(OUT)
print(f"[render_robot] -> {OUT}")
app.close()
