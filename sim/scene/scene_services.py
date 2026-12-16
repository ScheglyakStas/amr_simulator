"""Isaac Sim implementation of the scene services (same contract as amr_swarm.mock.world.MockWorld).

* ``spawn_order(order_id, cell)``: an orange stand plus a physical pallet resting on its rails.
* ``pickup(robot, order_id)``: the robot must be centred under the pallet (heading N/S, within 0.10 m / 5 deg), its
  lift raised (>= 0.035 m) and the pallet physically lifted off the rails (its bottom >= rail top + 1.5 cm). Then a
  fixed joint attaches the pallet to the robot's lift link, the stand is removed, and the pallet this robot delivered
  last time is deleted.
* ``release(robot)``: the robot must be centred on its own offload stand (heading E) carrying a pallet; the fixed
  joint is removed, so lowering the lift afterwards sets the pallet down on the stand by physics.

The pallet is a rigid body (25 kg): the warehouse's EUR pallet mesh for looks (its own mesh collider disabled) and
box colliders for the bottom boards (the outer ones rest on the stand rails at y = +-0.35..0.40, the middle one is
what the lift plate pushes), the nine blocks and the top deck.

All USD edits happen in service callbacks, which the scene node runs on Kit's main thread.
"""

from __future__ import annotations

import math

from amr_swarm.core.actions import ORDER_STAND_YAW
from amr_swarm.core.collision import any_overlap, box, robot_polygons

from . import props

PALLETS_ROOT = "/World/Pallets"
JOINTS_ROOT = "/World/PalletJoints"
PALLET_MASS = 25.0
# collision boxes in the pallet frame (origin: centre of the bottom face): (cx, cy, cz, sx, sy, sz)
PALLET_BOXES = (
    [(0.0, y, 0.011, 1.20, 0.10, 0.022) for y in (-0.35, 0.0, 0.35)]                    # bottom boards
    + [(x, y, 0.071, 0.14, 0.10, 0.098) for x in (-0.53, 0.0, 0.53) for y in (-0.35, 0.0, 0.35)]  # blocks
    + [(0.0, 0.0, 0.164, 1.20, 0.80, 0.088)]                                             # top deck
)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _yaw(q_wxyz) -> float:
    w, x, y, z = q_wxyz
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class SceneServices:
    def __init__(self, stage, grid, geom, names: list[str], stand_cfg: dict, pallet_url: str,
                 pallet_xy_offset: tuple[float, float] = (0.0, 0.0)):
        self.stage, self.grid, self.geom, self.names = stage, grid, geom, names
        self.stand_cfg = stand_cfg
        self.pallet_url = pallet_url
        self.pallet_xy_offset = pallet_xy_offset  # mesh bbox centre -> subtract to centre the visual
        self.homes = {n: grid.homes[i] for i, n in enumerate(names)}
        self.offloads = {n: grid.offloads[i] for i, n in enumerate(names)}
        self.private = set(self.homes.values()) | set(self.offloads.values())
        self.order_stands: dict[str, int] = {}      # order id -> cell
        self.carrying: dict[str, str] = {}           # robot -> pallet id
        self.delivered: dict[str, str] = {}          # robot -> pallet left on its offload stand
        self._robots = None                          # lazily created physics views (need a playing timeline)

    # ---- physics views
    def _robot_views(self):
        if self._robots is None:
            from isaacsim.core.experimental.prims import Articulation
            self._robots = {}
            for n in self.names:
                art = Articulation(f"/World/Robots/{n}")
                self._robots[n] = (art, int(art.get_dof_indices(["lift_joint"]).numpy()[0]))
        return self._robots

    def robot_pose(self, name: str) -> tuple[float, float, float]:
        art, _ = self._robot_views()[name]
        p, q = art.get_world_poses()
        p, q = p.numpy()[0], q.numpy()[0]
        return float(p[0]), float(p[1]), _yaw(q)

    def lift_q(self, name: str) -> float:
        art, idx = self._robot_views()[name]
        return float(art.get_dof_positions().numpy()[0][idx])

    @staticmethod
    def body_pose(path: str):
        """World pose (position, quaternion wxyz) of a rigid body straight from PhysX.

        Not through a tensor view (``RigidPrim``) on purpose: deleting a prim that a tensor view uses invalidates the
        shared physics simulation view, which breaks every view at once, the OmniGraph articulation controllers of all
        robots included (M3 finding). Pallets are deleted during the run, so they must never be in a view.
        """
        import omni.physx

        r = omni.physx.get_physx_interface().get_rigidbody_transformation(path)
        if not r["ret_val"]:
            raise RuntimeError(f"no rigid body at {path}")
        x, y, z = r["position"]
        qx, qy, qz, qw = r["rotation"]
        return (float(x), float(y), float(z)), (float(qw), float(qx), float(qy), float(qz))

    # ---- helpers
    def _centred(self, name: str, cell: int, yaws: tuple[float, ...]) -> str | None:
        x, y, yaw = self.robot_pose(name)
        o = self.geom.centre_offset
        gx, gy = x + o * math.cos(yaw), y + o * math.sin(yaw)
        cx, cy = self.grid.centre(cell)
        d = math.hypot(gx - cx, gy - cy)
        if d > 0.10:
            return f"{name} is {d:.3f} m from the centre of cell {cell}"
        dyaw = min(abs(_wrap(yaw - v)) for v in yaws)
        if dyaw > math.radians(5.0):
            return f"{name} heading is {math.degrees(dyaw):.1f} deg off"
        return None

    def _make_pallet(self, pid: str, x: float, y: float, z: float, yaw: float = 0.0) -> str:
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        path = f"{PALLETS_ROOT}/{pid}"
        root = UsdGeom.Xform.Define(self.stage, path)
        root.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        root.AddRotateZOp().Set(math.degrees(yaw))
        prim = root.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(PALLET_MASS)
        vis = self.stage.DefinePrim(f"{path}/visual", "Xform")
        vis.GetReferences().AddReference(self.pallet_url)
        UsdGeom.Xformable(vis).AddTranslateOp().Set(Gf.Vec3d(-self.pallet_xy_offset[0], -self.pallet_xy_offset[1], 0))
        # the mesh's own collider (a triangle mesh, not allowed on a dynamic body) is replaced by the boxes below:
        # remove its collision APIs in our layer (setting collisionEnabled on the referenced prim was not enough)
        from pxr import PhysxSchema
        removed = 0
        for p in Usd.PrimRange(vis, Usd.TraverseInstanceProxies()):
            if p.HasAPI(UsdPhysics.CollisionAPI):
                if p.IsInstanceProxy():
                    vis.SetInstanceable(False)
                for api in (UsdPhysics.CollisionAPI, UsdPhysics.MeshCollisionAPI, PhysxSchema.PhysxCollisionAPI):
                    if p.HasAPI(api):
                        p.RemoveAPI(api)
                removed += 1
        self.removed_mesh_colliders = getattr(self, "removed_mesh_colliders", 0) + removed
        for i, (cx, cy, cz, sx, sy, sz) in enumerate(PALLET_BOXES):
            cube = UsdGeom.Cube.Define(self.stage, f"{path}/collider{i}")
            cube.CreateSizeAttr(1.0)
            xf = UsdGeom.Xformable(cube)
            xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, cz))
            xf.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
            UsdGeom.Imageable(cube).MakeInvisible()
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        return path

    # ---- services
    def spawn_order(self, order_id: str, cell: int) -> tuple[bool, str]:
        g = self.grid
        if order_id in self.order_stands or self.stage.GetPrimAtPath(f"{PALLETS_ROOT}/{order_id}"):
            return False, f"order {order_id} exists"
        if not (0 <= cell < g.cols * g.rows) or not g.is_free(cell):
            return False, f"cell {cell} is not accessible"
        if cell in self.private:
            return False, f"cell {cell} is a private cell"
        if cell in self.order_stands.values():
            return False, f"cell {cell} already has a stand"
        cx, cy = g.centre(cell)
        area = [box(cx, cy, g.cell_size, g.cell_size)]
        for n in self.names:
            if any_overlap(robot_polygons(self.geom, self.robot_pose(n), loaded=n in self.carrying), area):
                return False, f"{n} is in cell {cell}"
        # order stands and their pallets lie along Y (they fit the N-S aisles; robots pick them up driving N or S)
        props.make_stand(self.stage, f"order_{order_id}", cx, cy, self.stand_cfg, color=props.STAND_COLOR,
                         yaw=ORDER_STAND_YAW)
        self._make_pallet(order_id, cx, cy, self.stand_cfg["height"] + 0.002, yaw=ORDER_STAND_YAW)
        self.order_stands[order_id] = cell
        print(f"[scene] order {order_id} at cell {cell}: stand + pallet (pallet mesh colliders removed so far: "
              f"{self.removed_mesh_colliders})", flush=True)
        return True, "ok"

    def pickup(self, robot: str, order_id: str) -> tuple[bool, str]:
        from pxr import Gf, UsdPhysics

        if robot not in self.names:
            return False, f"unknown robot {robot}"
        if robot in self.carrying:
            return False, f"{robot} already carries {self.carrying[robot]}"
        cell = self.order_stands.get(order_id)
        if cell is None:
            return False, f"no stand for order {order_id}"
        err = self._centred(robot, cell, (ORDER_STAND_YAW, ORDER_STAND_YAW - math.pi))
        if err:
            return False, err
        q = self.lift_q(robot)
        if q < 0.035:
            return False, f"lift at {q:.3f} m: the pallet is not raised"
        pp, pq = self.body_pose(f"{PALLETS_ROOT}/{order_id}")
        lifted = float(pp[2]) - self.stand_cfg["height"]
        if lifted < 0.015:
            return False, f"pallet only {lifted * 100:.1f} cm above the rails"
        # fixed joint lift link -> pallet at their current relative pose
        lp, lq = self.body_pose(f"/World/Robots/{robot}/lift")
        T_lift = Gf.Matrix4d().SetRotateOnly(Gf.Quatd(*[float(v) for v in lq])).SetTranslateOnly(Gf.Vec3d(*map(float, lp)))
        T_pal = Gf.Matrix4d().SetRotateOnly(Gf.Quatd(*[float(v) for v in pq])).SetTranslateOnly(Gf.Vec3d(*map(float, pp)))
        rel = T_pal * T_lift.GetInverse()  # pallet in the lift frame (row-vector convention)
        j = UsdPhysics.FixedJoint.Define(self.stage, f"{JOINTS_ROOT}/{robot}")
        j.CreateBody0Rel().SetTargets([f"/World/Robots/{robot}/lift"])
        j.CreateBody1Rel().SetTargets([f"{PALLETS_ROOT}/{order_id}"])
        j.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in rel.ExtractTranslation()]))
        r = rel.ExtractRotationQuat()
        j.CreateLocalRot0Attr(Gf.Quatf(float(r.GetReal()), *[float(v) for v in r.GetImaginary()]))
        j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        self.stage.RemovePrim(f"{props.STANDS_ROOT}/order_{order_id}")
        del self.order_stands[order_id]
        msg = "ok"
        old = self.delivered.pop(robot, None)
        if old:
            self.stage.RemovePrim(f"{PALLETS_ROOT}/{old}")
            msg = f"ok (removed delivered pallet {old})"
        self.carrying[robot] = order_id
        return True, msg

    def release(self, robot: str) -> tuple[bool, str]:
        if robot not in self.names:
            return False, f"unknown robot {robot}"
        pid = self.carrying.get(robot)
        if pid is None:
            return False, f"{robot} carries nothing"
        err = self._centred(robot, self.offloads[robot], (0.0,))
        if err:
            return False, err
        self.stage.RemovePrim(f"{JOINTS_ROOT}/{robot}")
        del self.carrying[robot]
        self.delivered[robot] = pid
        return True, "ok"
