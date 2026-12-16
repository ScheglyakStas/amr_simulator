"""Kinematic stand-in for the Isaac Sim scene (pure Python, no ROS).

* Robots are unicycles driven by (v, w) commands with a first-order velocity lag; their pose is the drive-axle pose
  (like ``/rN/odom`` in the sim). The lift follows its target at ``lift_speed``.
* Stands and pallets follow the scene-service contract (``amr_swarm_interfaces/srv``): ``spawn_order`` puts a stand
  with a pallet in a cell (order stands lie along Y), ``pickup`` checks the robot is centred under it (heading N/S,
  lift raised), attaches the pallet, removes the stand and deletes the pallet this robot delivered last; ``release``
  puts the carried pallet on the robot's offload stand (centred, heading E).
* Collisions are checked independently of the grid model (``core.collision``): robot-robot (bodies and carried
  pallets), robot-static (5 cm map), robot body vs. stand posts (a carried pallet rides above them), and carried
  pallet vs. pallets on stands. Each new contact is reported once.

``set_pose`` teleports a robot; it exists for tests only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..core.actions import ORDER_STAND_YAW
from ..core.collision import any_overlap, box, pallet_polygon, polygon_hits_map, robot_polygons, stand_polygons
from ..core.geometry import E, RobotGeometry, heading_yaw, rest_axle_offset
from ..core.grid import FineMap, Grid


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class MockRobot:
    name: str
    home: int
    offload: int
    x: float
    y: float
    yaw: float
    v: float = 0.0
    w: float = 0.0
    v_cmd: float = 0.0
    w_cmd: float = 0.0
    lift_q: float = 0.0
    lift_target: float = 0.0
    wheel_l: float = 0.0
    wheel_r: float = 0.0
    carrying: str | None = None   # pallet (= order) id
    delivered: str | None = None  # pallet left on this robot's offload stand


@dataclass
class Stand:
    cell: int
    kind: str                      # "order" | "offload"
    owner: str                     # order id or robot name
    pallet: str | None = None


@dataclass
class Pallet:
    id: str
    x: float
    y: float
    yaw: float = 0.0
    on: str = "stand"              # "stand" | robot name


@dataclass
class Contact:
    t: float
    kind: str                      # robot-robot | robot-static | robot-stand | pallet-pallet
    a: str
    b: str


@dataclass
class MockWorld:
    grid: Grid
    geom: RobotGeometry
    names: list[str]
    stand_cfg: dict
    fine: FineMap | None = None
    wheel_radius: float = 0.0811
    wheel_base: float = 0.579
    vel_tau: float = 0.08
    lift_speed: float = 0.2
    lift_up_min: float = 0.035
    pos_tol: float = 0.10
    yaw_tol: float = math.radians(5.0)
    t: float = 0.0
    robots: dict[str, MockRobot] = field(default_factory=dict)
    stands: dict[int, Stand] = field(default_factory=dict)
    pallets: dict[str, Pallet] = field(default_factory=dict)
    contacts: set[tuple[str, str, str]] = field(default_factory=set)
    events: list[Contact] = field(default_factory=list)

    def __post_init__(self):
        if len(self.names) > self.grid.max_robots:
            raise ValueError(f"{len(self.names)} robots, the grid has room for {self.grid.max_robots}")
        for i, n in enumerate(self.names):
            home, off = self.grid.homes[i], self.grid.offloads[i]
            cx, cy = self.grid.centre(home)
            dx, dy = rest_axle_offset(self.geom, E)
            self.robots[n] = MockRobot(n, home, off, cx + dx, cy + dy, heading_yaw(E))
            self.stands[off] = Stand(off, "offload", n)

    # ---- commands
    def set_cmd(self, name: str, v: float, w: float) -> None:
        r = self.robots[name]
        r.v_cmd, r.w_cmd = float(v), float(w)

    def set_lift(self, name: str, q: float) -> None:
        self.robots[name].lift_target = min(max(float(q), 0.0), 0.04)

    def set_pose(self, name: str, x: float, y: float, yaw: float) -> None:
        r = self.robots[name]
        r.x, r.y, r.yaw = x, y, yaw

    # ---- geometry helpers
    def centre(self, r: MockRobot) -> tuple[float, float]:
        o = self.geom.centre_offset
        return r.x + o * math.cos(r.yaw), r.y + o * math.sin(r.yaw)

    def lift_centre(self, r: MockRobot) -> tuple[float, float]:
        o = self.geom.pallet_centre_x
        return r.x + o * math.cos(r.yaw), r.y + o * math.sin(r.yaw)

    def polygons(self, r: MockRobot):
        return robot_polygons(self.geom, (r.x, r.y, r.yaw), loaded=r.carrying is not None)

    def _centred(self, r: MockRobot, cell: int, yaws: tuple[float, ...]) -> str | None:
        cx, cy = self.grid.centre(cell)
        gx, gy = self.centre(r)
        d = math.hypot(gx - cx, gy - cy)
        if d > self.pos_tol:
            return f"{r.name} is {d:.3f} m from the centre of cell {cell}"
        dyaw = min(abs(wrap(r.yaw - y)) for y in yaws)
        if dyaw > self.yaw_tol:
            return f"{r.name} heading is {math.degrees(dyaw):.1f} deg off"
        return None

    # ---- simulation
    def step(self, dt: float) -> None:
        a = 1.0 - math.exp(-dt / self.vel_tau) if self.vel_tau > 0 else 1.0
        for r in self.robots.values():
            r.v += (r.v_cmd - r.v) * a
            r.w += (r.w_cmd - r.w) * a
            # exact unicycle integration over dt
            if abs(r.w) < 1e-9:
                r.x += r.v * math.cos(r.yaw) * dt
                r.y += r.v * math.sin(r.yaw) * dt
            else:
                y2 = r.yaw + r.w * dt
                r.x += r.v / r.w * (math.sin(y2) - math.sin(r.yaw))
                r.y -= r.v / r.w * (math.cos(y2) - math.cos(r.yaw))
                r.yaw = y2
            r.yaw = wrap(r.yaw)
            r.wheel_l += (r.v - r.w * self.wheel_base / 2) / self.wheel_radius * dt
            r.wheel_r += (r.v + r.w * self.wheel_base / 2) / self.wheel_radius * dt
            dq = r.lift_target - r.lift_q
            r.lift_q += max(-self.lift_speed * dt, min(self.lift_speed * dt, dq))
            if r.carrying:
                p = self.pallets[r.carrying]
                p.x, p.y = self.lift_centre(r)
                p.yaw = r.yaw
        self.t += dt

    # ---- scene services
    def spawn_order(self, order_id: str, cell: int) -> tuple[bool, str]:
        g = self.grid
        if order_id in self.pallets:
            return False, f"order {order_id} exists"
        if not (0 <= cell < g.cols * g.rows) or not g.is_free(cell):
            return False, f"cell {cell} is not accessible"
        if cell in self.stands:
            return False, f"cell {cell} already has a stand"
        if any(cell in (r.home, r.offload) for r in self.robots.values()):
            return False, f"cell {cell} is a private cell"
        cx, cy = g.centre(cell)
        area = [box(cx, cy, g.cell_size, g.cell_size)]
        for r in self.robots.values():
            if any_overlap(self.polygons(r), area):
                return False, f"{r.name} is in cell {cell}"
        self.stands[cell] = Stand(cell, "order", order_id, order_id)
        self.pallets[order_id] = Pallet(order_id, cx, cy, ORDER_STAND_YAW)  # order stands lie along Y
        return True, "ok"

    def pickup(self, robot: str, order_id: str) -> tuple[bool, str]:
        r = self.robots.get(robot)
        if r is None:
            return False, f"unknown robot {robot}"
        if r.carrying:
            return False, f"{robot} already carries {r.carrying}"
        st = next((s for s in self.stands.values() if s.kind == "order" and s.owner == order_id), None)
        if st is None:
            return False, f"no stand for order {order_id}"
        err = self._centred(r, st.cell, (ORDER_STAND_YAW, ORDER_STAND_YAW - math.pi))  # driving N or S
        if err:
            return False, err
        if r.lift_q < self.lift_up_min:
            return False, f"lift at {r.lift_q:.3f} m: the pallet is not raised"
        del self.stands[st.cell]
        msg = "ok"
        if r.delivered and r.delivered in self.pallets:
            del self.pallets[r.delivered]
            self.stands[r.offload].pallet = None
            msg = f"ok (removed delivered pallet {r.delivered})"
        r.delivered = None
        r.carrying = order_id
        self.pallets[order_id].on = robot
        return True, msg

    def release(self, robot: str) -> tuple[bool, str]:
        r = self.robots.get(robot)
        if r is None:
            return False, f"unknown robot {robot}"
        if not r.carrying:
            return False, f"{robot} carries nothing"
        err = self._centred(r, r.offload, (0.0,))
        if err:
            return False, err
        p = self.pallets[r.carrying]
        p.on = "stand"
        p.x, p.y = self.grid.centre(r.offload)
        p.yaw = 0.0
        self.stands[r.offload].pallet = p.id
        r.delivered, r.carrying = r.carrying, None
        return True, "ok"

    # ---- collisions
    def check_collisions(self) -> list[Contact]:
        now: set[tuple[str, str, str]] = set()
        rs = list(self.robots.values())
        polys = {r.name: self.polygons(r) for r in rs}
        for i, a in enumerate(rs):
            for b in rs[i + 1:]:
                if any_overlap(polys[a.name], polys[b.name]):
                    now.add(("robot-robot", a.name, b.name))
            if self.fine is not None and any(polygon_hits_map(p, self.fine) for p in polys[a.name]):
                now.add(("robot-static", a.name, "map"))
        lx, ly, ls = self.stand_cfg["leg_x"], self.stand_cfg["leg_y"], self.stand_cfg["leg_size"]
        for st in self.stands.values():
            legs = stand_polygons(*self.grid.centre(st.cell), lx, ly, ls,
                                  ORDER_STAND_YAW if st.kind == "order" else 0.0)
            sp = None
            if st.pallet:
                p = self.pallets[st.pallet]
                sp = [pallet_polygon(p.x, p.y, self.geom.pallet_size, p.yaw)]
            for r in rs:
                # body only: a carried pallet rides above the posts (post tops 0.235 m, pallet bottom 0.270 m)
                if any_overlap(polys[r.name][:1], legs):
                    now.add(("robot-stand", r.name, f"stand@{st.cell}"))
                if sp is not None and r.carrying and any_overlap(
                        [robot_polygons(self.geom, (r.x, r.y, r.yaw), loaded=True)[1]], sp):
                    now.add(("pallet-pallet", r.name, f"pallet@{st.cell}"))
        new = [Contact(self.t, *c) for c in sorted(now - self.contacts)]
        self.contacts = now
        self.events.extend(new)
        return new

    # ---- reporting
    def scene_dict(self) -> dict:
        return {
            "t": round(self.t, 3),
            "robots": {n: {"x": round(r.x, 4), "y": round(r.y, 4), "yaw": round(r.yaw, 4),
                           "lift": round(r.lift_q, 4), "carrying": r.carrying, "delivered": r.delivered}
                       for n, r in self.robots.items()},
            "stands": [{"cell": s.cell, "kind": s.kind, "owner": s.owner, "pallet": s.pallet}
                       for s in self.stands.values()],
            "contacts": len(self.events),
        }
