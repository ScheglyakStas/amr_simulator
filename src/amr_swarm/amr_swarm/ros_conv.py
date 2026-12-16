"""Conversions between core objects and amr_swarm_interfaces messages."""

from __future__ import annotations

import numpy as np

from .core.grid import Grid


def grid_to_msg(grid: Grid, robot_names: list[str], centre_offset: float):
    from amr_swarm_interfaces.msg import GridInfo

    msg = GridInfo()
    msg.header.frame_id = "world"
    msg.cell_size = float(grid.cell_size)
    msg.origin_x, msg.origin_y = float(grid.origin[0]), float(grid.origin[1])
    msg.cols, msg.rows = int(grid.cols), int(grid.rows)
    msg.accessible = grid.accessible.astype("uint8").flatten().tolist()
    msg.turn_mask = grid.turn_mask.astype("uint8").flatten().tolist()
    msg.motion_mask = grid.motion.astype("uint8").flatten().tolist()
    msg.robot_names = list(robot_names)
    msg.home_cells = [int(i) for i in grid.homes[:len(robot_names)]]
    msg.offload_cells = [int(i) for i in grid.offloads[:len(robot_names)]]
    msg.start_heading = int(grid.start_heading)
    msg.robot_centre_offset = float(centre_offset)
    return msg


def msg_to_grid(msg) -> tuple[Grid, list[str], float]:
    """(grid with homes / offloads of the robots in the message, robot names, robot centre offset)."""
    rows, cols = int(msg.rows), int(msg.cols)
    grid = Grid(float(msg.cell_size), cols, rows, (float(msg.origin_x), float(msg.origin_y)),
                np.array(list(msg.accessible), dtype=bool).reshape(rows, cols),
                np.array(list(msg.turn_mask), dtype=np.uint8).reshape(rows, cols),
                [int(i) for i in msg.home_cells], [int(i) for i in msg.offload_cells], [], int(msg.start_heading),
                np.array(list(msg.motion_mask), dtype=np.uint8).reshape(rows, cols) if len(msg.motion_mask) else None)
    return grid, list(msg.robot_names), float(msg.robot_centre_offset)


def latched_qos():
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

    return QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


def plan_to_msg(plan, plan_id: int, order_id: str = "", purpose: str = "", round_: int = 0, priority: float = 0.0):
    from amr_swarm_interfaces.msg import Plan as PlanMsg

    m = PlanMsg()
    m.agent, m.plan_id, m.t0 = plan.agent, int(plan_id), int(plan.t0)
    m.order_id, m.purpose = order_id, purpose
    m.round, m.priority = int(round_), float(priority)
    m.cells = [int(s.cell) for s in plan.states]
    m.headings = [int(s.h) for s in plan.states]
    m.actions = [int(a) for a in plan.actions]
    m.fp_cells = [int(c) for fp in plan.footprints for c in fp]
    m.fp_len = [len(fp) for fp in plan.footprints]
    return m


def msg_to_plan(m):
    from .core.actions import Act, State
    from .core.plan import Plan

    states = [State(int(c), int(h)) for c, h in zip(m.cells, m.headings)]
    fps, i = [], 0
    for n in m.fp_len:
        fps.append(tuple(int(c) for c in m.fp_cells[i:i + n]))
        i += n
    return Plan(m.agent, int(m.t0), states, [Act(int(a)) for a in m.actions], fps)


def stamp(t: float):
    from builtin_interfaces.msg import Time

    ns = int(round(t * 1e9))
    return Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def to_sec(stamp_msg) -> float:
    return stamp_msg.sec + stamp_msg.nanosec * 1e-9


def latest_qos():
    """Newest message only: for poses and joint states consumed by controllers."""
    from rclpy.qos import QoSProfile, ReliabilityPolicy

    return QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
