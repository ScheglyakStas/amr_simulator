"""Isaac Sim side of the iw.hub swarm demo.

    sim/isaac_python.sh sim/run_sim.py --robots 4 [--headless] [--grid-only] [--frames N] [--screenshot out/x.png]

(sim/isaac_python.sh runs Kit's Python with Isaac Sim's bundled ROS 2 Lyrical; no ROS needs to be sourced.)

Steps: load full_warehouse.usd and remove the ground clutter -> build the fine occupancy map from PhysX colliders and
the 1.5 m navigation grid (out/grid.json, out/grid.png, out/fine_map.npz) -> spawn N iw.hub robots at their home
cells (on the -x wall, heading +x) and the offload stands (on the +x wall) -> per-robot ROS 2 bridge graphs and
/clock -> publish /warehouse/grid -> play.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
try:
    import amr_swarm  # noqa: F401  (from the sourced colcon install)
except ImportError:
    sys.path.insert(0, str(ROOT / "src" / "amr_swarm"))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--robots", type=int, default=None, help="number of robots (default: config robots.count)")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--grid-only", action="store_true", help="build and save the grid, then exit")
parser.add_argument("--frames", type=int, default=0, help="exit after this many frames (0 = run until closed)")
parser.add_argument("--screenshots", type=str, default=None,
                    help="capture every camera of config 'camera' to DIR/<name>.png")
parser.add_argument("--screenshot-frame", type=int, default=120, help="frame at which the screenshots are taken")
parser.add_argument("--follow-shots", type=str, default=None, help="capture a camera following r0 to DIR/<frame>.png")
parser.add_argument("--follow-every", type=int, default=900, help="frames between follow shots")
parser.add_argument("--follow-robot", type=str, default="r0")
parser.add_argument("--omap-dump", action="store_true", help="save the raw occupancy-map output (debugging)")
parser.add_argument("--config", type=str, default=str(ROOT / "config" / "demo.yaml"))
parser.add_argument("--show-grid", action="store_true", help="debug: draw the navigation grid on the floor (the demo "
                    "shows the map in the fleet monitor window, not in the 3D scene)")
parser.add_argument("--ui-shots", type=str, default=None,
                    help="GUI mode: capture the whole app window (viewport + panel) to DIR/ui_<frame>.png")
parser.add_argument("--ui-shot-every", type=int, default=1800, help="frames between window captures")
args, _ = parser.parse_known_args()

import yaml  # noqa: E402
from isaacsim import SimulationApp  # noqa: E402

WINDOW = yaml.safe_load(Path(args.config).read_text()).get("window", {})
FPS_BIT = 1 << 0  # viewport display options: bit 0 = FPS overlay (3094 = the standalone default without it)
app = SimulationApp({
    "headless": args.headless, "renderer": "RaytracedLighting",
    "width": WINDOW.get("width", 1920), "height": WINDOW.get("height", 1920),                # render resolution
    "window_width": WINDOW.get("width", 1920), "window_height": WINDOW.get("height", 1920),  # application window
    "hide_ui": bool(WINDOW.get("viewport_only", True)) if not args.headless else None,       # viewport only
    "display_options": 3094 | (FPS_BIT if WINDOW.get("show_fps", True) else 0),
})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.utils.app import enable_extension  # noqa: E402
from isaacsim.core.experimental.utils.stage import is_stage_loading  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402

for ext in ("isaacsim.ros2.bridge", "isaacsim.asset.gen.omap", "isaacsim.robot.wheeled_robots",
            "isaacsim.sensors.physics"):
    enable_extension(ext)
app.update()


def show_fps_overlay() -> None:
    """GUI mode: make sure the viewport's FPS overlay is on (per-viewport HUD settings persist between sessions and
    would win over the display_options passed to SimulationApp)."""
    import carb
    from omni.kit.viewport.utility import get_active_viewport

    vp = get_active_viewport()
    if vp is None:
        return
    st = carb.settings.get_settings()
    st.set(f"/persistent/app/viewport/{vp.id}/hud/visible", True)
    st.set(f"/persistent/app/viewport/{vp.id}/hud/renderFPS/visible", True)


if not args.headless and WINDOW.get("show_fps", True):
    show_fps_overlay()
if not args.headless and WINDOW.get("camera_speed") is not None:
    import carb  # noqa: E402

    # the speed persists between sessions (the user changes it with the scroll wheel / viewport menu): reset it here
    carb.settings.get_settings().set("/persistent/app/viewport/camMoveVelocity", float(WINDOW["camera_speed"]))

from amr_swarm.colors import robot_color  # noqa: E402
from amr_swarm.core.geometry import E, RobotGeometry, heading_yaw, rest_axle_offset  # noqa: E402
from amr_swarm.core.grid import build_grid, layout_for, render, write_png  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402
from scene import grid_builder, props, robots, warehouse  # noqa: E402

OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)


def log(msg: str) -> None:
    print(f"[run_sim] {msg}", flush=True)


def wait_loading() -> None:
    for _ in range(3):
        app.update()
    while is_stage_loading():
        app.update()


def set_camera(stage, path: str, eye, target, focal: float = 18.0) -> str:
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 500.0))
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    xf = UsdGeom.Xformable(cam)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(view.GetInverse())
    try:
        from omni.kit.viewport.utility import get_active_viewport
        vp = get_active_viewport()
        if vp is not None:
            vp.camera_path = path
    except ImportError:
        pass
    return path


def capture_window(path: str) -> None:
    """The whole application window (viewport, panel and all), GUI mode only."""
    from omni.kit.renderer_capture import acquire_renderer_capture_interface

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cap = acquire_renderer_capture_interface()
    cap.capture_next_frame_swapchain(path)
    app.update()
    cap.wait_async_capture()
    log(f"window capture -> {path}")


def capture(path: str) -> None:
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

    vp = get_active_viewport()
    if vp is None:
        log("no viewport: screenshot skipped")
        return
    capture_viewport_to_file(vp, file_path=path)
    for _ in range(10):  # the capture completes asynchronously
        app.update()
    log(f"screenshot -> {path}")


def main() -> int:
    cfg = yaml.safe_load(Path(args.config).read_text())
    measured = yaml.safe_load((ROOT / "config" / "measured.yaml").read_text())
    derived, chosen = measured["derived"], measured["chosen"]
    pallet_size = measured["usd"]["pallets"][chosen["pallet"]]["bbox"]["size"][:2]
    geom = RobotGeometry.from_measured(derived, pallet_size)
    n_robots = args.robots if args.robots is not None else cfg["robots"]["count"]
    assets = get_assets_root_path()

    # ---- stage + warehouse
    ctx = omni.usd.get_context()
    ctx.new_stage()
    app.update()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    t0 = time.time()
    warehouse.load(stage, assets + cfg["warehouse"]["asset"])
    wait_loading()
    log(f"warehouse loaded in {time.time() - t0:.1f}s")
    rep = warehouse.declutter(stage, cfg["warehouse"]["clutter_families"], cfg["warehouse"]["clutter_max_bottom"])
    log(rep.summary())
    log("rack rows: " + ", ".join(f"x[{a:.2f},{b:.2f}] y[{c:.2f},{d:.2f}]" for a, b, c, d in rep.rack_rows))
    SimulationManager.setup_simulation(dt=cfg["physics"]["dt"], device=cfg["physics"]["device"])
    app.update()

    # ---- grid
    gc = cfg["grid"]
    bounds = tuple(cfg["warehouse"]["bounds"])
    layout = layout_for(bounds, gc["cell_size"], gc["fine_res"], tuple(gc["offset"]))
    seed = (0.5 * (bounds[0] + bounds[1]), bounds[2] + 3.0)  # open floor south of the racks
    fine, info = grid_builder.generate_fine_map(app, layout, tuple(gc["z_band"]), seed,
                                                debug_dump=str(OUT / "omap_raw.npz") if args.omap_dump else None)
    log(f"fine map {info}")
    fine.save(OUT / "fine_map.npz")
    grid = build_grid(fine, layout, geom, gc["turn_margin"], gc.get("edge_tolerance", 0.0))
    grid.save(OUT / "grid.json")
    write_png(OUT / "grid.png", render(grid, fine, n_robots=n_robots, scale=1))
    full = int((grid.turn_mask == 0xFF).sum())
    none_ = int(((grid.turn_mask == 0) & grid.accessible).sum())
    stats = {"cols": grid.cols, "rows": grid.rows, "origin": [round(v, 3) for v in grid.origin],
             "accessible": grid.n_accessible, "all_turns": full, "no_turns": none_,
             "partial_turns": grid.n_accessible - full - none_, "dropped": len(grid.dropped),
             "homes": len(grid.homes), "offloads": len(grid.offloads), "max_robots": grid.max_robots,
             "declutter": rep.summary()}
    (OUT / "grid_stats.json").write_text(json.dumps(stats, indent=1))
    log(f"grid {stats}")
    if args.grid_only:
        return 0
    if n_robots > grid.max_robots:
        log(f"ERROR: {n_robots} robots requested, the grid has room for {grid.max_robots}")
        return 2

    # ---- robots, stands, bridge graphs
    asset = assets + chosen["robot_asset"]
    names = [f"{cfg['robots']['name_prefix']}{i}" for i in range(n_robots)]
    robots.create_clock_graph()
    for i, name in enumerate(names):
        cx, cy = grid.centre(grid.homes[i])
        dx, dy = rest_axle_offset(geom, E)
        spawn = (cx + dx, cy + dy, robots.SPAWN_Z)
        path = robots.spawn_robot(stage, name, asset, spawn[0], spawn[1], heading_yaw(E), spawn[2])
        robots.create_robot_graph(name, path, derived["wheel_radius"], derived["wheel_base"], spawn, heading_yaw(E))
        ox, oy = grid.centre(grid.offloads[i])
        props.make_stand(stage, f"offload_{name}", ox, oy, cfg["stand"], color=props.OFFLOAD_COLOR)
    wait_loading()
    log(f"spawned {n_robots} robots: " + ", ".join(
        f"{n}@{grid.colrow(grid.homes[i])}->{grid.colrow(grid.offloads[i])}" for i, n in enumerate(names)))

    from pxr import Sdf
    from scene.ros_scene_node import SceneNode
    from scene.scene_services import SceneServices

    pallet_url = assets + chosen["pallet_asset"]
    Sdf.Layer.FindOrOpen(pallet_url)  # fetch the hosted pallet asset now, not at the first order
    pb = measured["usd"]["pallets"][chosen["pallet"]]["bbox"]
    pallet_offset = (0.5 * (pb["min"][0] + pb["max"][0]), 0.5 * (pb["min"][1] + pb["max"][1]))
    services = SceneServices(stage, grid, geom, names, cfg["stand"], pallet_url, pallet_offset)
    scene = SceneNode(grid, names, geom.centre_offset, services)
    log("published /warehouse/grid, serving /scene/{spawn_order,pickup,release}")
    from scene.contacts import ContactMonitor
    contacts = ContactMonitor(stage, names, scene.publish_contact, SimulationManager.get_simulation_time, log)
    if args.show_grid:
        props.make_grid_overlay(stage, grid, [robot_color(i) for i in range(n_robots)])
        log("grid overlay on")

    cams = cfg["camera"]
    for cname, cam in cams.items():
        set_camera(stage, f"/World/Cameras/{cname}", cam["eye"], cam["target"], cam.get("focal", 18.0))
    set_camera(stage, "/World/Cameras/overview", cams["overview"]["eye"], cams["overview"]["target"],
               cams["overview"].get("focal", 18.0))

    app_utils.play(commit=True)
    frame = 0
    t_start = time.time()
    from rclpy.executors import ExternalShutdownException
    try:
        try:
            while app.is_running():
                app.update()
                if not scene.spin_once():
                    log("interrupted")
                    break
                frame += 1
                if args.ui_shots and not args.headless and frame % args.ui_shot_every == 0:
                    capture_window(str(Path(args.ui_shots) / f"ui_{frame:07d}.png"))
                if args.screenshots and frame == args.screenshot_frame:
                    Path(args.screenshots).mkdir(parents=True, exist_ok=True)
                    for cname, cam in cams.items():
                        set_camera(stage, f"/World/Cameras/{cname}", cam["eye"], cam["target"], cam.get("focal", 18.0))
                        for _ in range(30):  # let the renderer settle on the new view
                            app.update()
                            scene.spin_once()
                        capture(str(Path(args.screenshots) / f"{cname}.png"))
                    set_camera(stage, "/World/Cameras/overview", cams["overview"]["eye"], cams["overview"]["target"],
               cams["overview"].get("focal", 18.0))
                if args.follow_shots and frame % args.follow_every == 0:
                    x, y, yaw = services.robot_pose(args.follow_robot)
                    eye = (x - 4.0 * math.cos(yaw) - 2.0 * math.sin(yaw), y - 4.0 * math.sin(yaw) + 2.0 * math.cos(yaw), 2.6)
                    set_camera(stage, "/World/Cameras/follow", eye, (x, y, 0.3))
                    for _ in range(8):
                        app.update()
                        scene.spin_once()
                    Path(args.follow_shots).mkdir(parents=True, exist_ok=True)
                    capture(str(Path(args.follow_shots) / f"{frame:07d}.png"))
                    set_camera(stage, "/World/Cameras/overview", cams["overview"]["eye"], cams["overview"]["target"],
               cams["overview"].get("focal", 18.0))
                if frame % 600 == 0:
                    log(f"frame {frame}, sim {SimulationManager.get_simulation_time():.1f}s, "
                        f"wall {time.time() - t_start:.1f}s")
                if args.frames and frame >= args.frames:
                    break
        except (KeyboardInterrupt, ExternalShutdownException):  # Ctrl+C: rclpy's handler shuts the context down
            log("interrupted")
    finally:
        log(f"stopping after {frame} frames ({SimulationManager.get_simulation_time():.1f}s sim, "
            f"{time.time() - t_start:.1f}s wall)")
        log(f"contacts: {contacts.count} {contacts.by_kind}")
        contacts.close()
        app_utils.stop(commit=True)
        scene.shutdown()
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
    finally:
        app.close()
    sys.exit(code)
