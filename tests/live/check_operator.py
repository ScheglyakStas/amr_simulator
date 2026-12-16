"""Check the operator commands (fleet monitor buttons) against a running fleet (mock or Isaac Sim).

    python3 tests/live/check_operator.py --kill r2 --kill-at 60 --deactivate r4 --deactivate-at 80 --activate-at 220

Kills one robot, deactivates another (retrying while it carries a pallet: the button is greyed out then), waits
until it is INACTIVE at its home cell, activates it again and checks it goes back to work. Prints a JSON report and
exits non-zero on failure. Times are seconds of the run (sim time since the epoch).
"""

import argparse
import json
import sys
import time

import rclpy
import rclpy.parameter
from amr_swarm_interfaces.msg import Epoch, GridInfo, OrderArray, RobotState
from amr_swarm_interfaces.srv import RobotCommand

from amr_swarm.ros_conv import latched_qos, msg_to_grid

ap = argparse.ArgumentParser()
ap.add_argument("--kill", default="r2")
ap.add_argument("--kill-at", type=float, default=60.0)
ap.add_argument("--kill-when", choices=("any", "moving", "loaded"), default="loaded",
                help="after --kill-at, wait until the robot is in the middle of a move (moving), also carrying a "
                     "pallet (loaded), or kill at once (any)")
ap.add_argument("--deactivate", default="r4")
ap.add_argument("--deactivate-at", type=float, default=80.0)
ap.add_argument("--activate-at", type=float, default=220.0)
ap.add_argument("--end-at", type=float, default=300.0)
args = ap.parse_args()

rclpy.init()
node = rclpy.create_node("check_operator", parameter_overrides=[
    rclpy.parameter.Parameter("use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True)])
S: dict = {"grid": None, "epoch": None, "states": {}, "orders": {}}
node.create_subscription(GridInfo, "/warehouse/grid", lambda m: S.__setitem__("grid", msg_to_grid(m)), latched_qos())
node.create_subscription(Epoch, "/fleet/epoch", lambda m: S.__setitem__("epoch", m), latched_qos())
node.create_subscription(RobotState, "/fleet/state", lambda m: S["states"].__setitem__(m.name, m), 200)
node.create_subscription(OrderArray, "/orders", lambda m: S.__setitem__("orders", {o.id: o for o in m.orders}),
                         latched_qos())
report = {"steps": [], "ok": True}


def step(name: str, ok: bool, **kw) -> None:
    report["steps"].append({"step": name, "ok": bool(ok), **kw})
    report["ok"] &= bool(ok)
    print(json.dumps(report["steps"][-1]), flush=True)


def run_t() -> float:
    e = S["epoch"]
    return node.get_clock().now().nanoseconds * 1e-9 - e.t0 if e is not None else -1e9


def spin_until(pred, timeout_wall: float) -> bool:
    end = time.time() + timeout_wall
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
        if pred():
            return True
    return False


def command(robot: str, cmd: str):
    cli = node.create_client(RobotCommand, f"/{robot}/command")
    if not cli.wait_for_service(timeout_sec=10.0):
        return False, "service not available"
    fut = cli.call_async(RobotCommand.Request(command=cmd))
    spin_until(lambda: fut.done(), 10.0)
    r = fut.result()
    return (bool(r.ok), r.message) if r is not None else (False, "no response")


spin_until(lambda: S["grid"] is not None and S["epoch"] is not None, 120.0)
grid, names, _ = S["grid"]
home = {n: grid.homes[i] for i, n in enumerate(names)}

# ---- kill
spin_until(lambda: run_t() >= args.kill_at, 3600.0)


def kill_moment() -> bool:
    st = S["states"].get(args.kill)
    if st is None or args.kill_when == "any":
        return True
    moving = st.executing >= 0 and int(st.cell) != home[args.kill] and st.mode in ("TO_PICKUP", "TO_OFFLOAD", "HOME",
                                                                                    "DELIVER", "BLOCKED")
    return moving and (st.loaded or args.kill_when == "moving")


spin_until(kill_moment, 1800.0)
st0 = S["states"].get(args.kill)
fetch = st0.order_id if st0 is not None and not st0.loaded else ""
ok, msg = command(args.kill, "kill")
step("kill accepted", ok, msg=msg, was_loaded=bool(st0.loaded) if st0 else None, order=st0.order_id if st0 else "")
spin_until(lambda: S["states"][args.kill].status == "KILLED", 30.0)
k = S["states"][args.kill]
step("killed robot reports KILLED and blocks cells", k.status == "KILLED" and len(k.blocked_cells) > 0,
     cells=[grid.colrow(int(c)) for c in k.blocked_cells])
pos = (k.x, k.y)
ok, msg = command(args.kill, "activate")
step("a killed robot cannot be activated", not ok, msg=msg)
if st0 is not None and st0.loaded:
    carried = st0.order_id
    spin_until(lambda: S["orders"].get(carried) is not None and S["orders"][carried].state == "LOST", 30.0)
    o = S["orders"].get(carried)
    step("the carried pallet counts as lost", o is not None and o.state == "LOST", order=carried,
         state=o.state if o else None)
    step("killed while carrying: the pallet stays on it", k.loaded)
if fetch:
    spin_until(lambda: S["orders"].get(fetch) is not None and S["orders"][fetch].robot != args.kill, 30.0)
    o = S["orders"].get(fetch)
    step("its fetch order is reopened / taken by another robot", o is not None and o.robot != args.kill,
         order=fetch, state=o.state if o else None, robot=o.robot if o else None)

# ---- deactivate (retry while it carries a pallet)
spin_until(lambda: run_t() >= args.deactivate_at, 3600.0)
refused = None
for _ in range(200):
    ok, msg = command(args.deactivate, "deactivate")
    if ok:
        break
    refused = msg
    spin_until(lambda: False, 1.0)
step("deactivate accepted", ok, msg=msg, refused_before=refused)
reached = spin_until(lambda: S["states"][args.deactivate].status == "INACTIVE", 900.0)
d = S["states"][args.deactivate]
step("deactivated robot becomes INACTIVE at its home cell", reached and int(d.cell) == home[args.deactivate],
     status=d.status, cell=grid.colrow(int(d.cell)), home=grid.colrow(home[args.deactivate]), run_t=round(run_t(), 1))
step("inactive robot has no order", d.order_id == "" and not d.loaded, order=d.order_id)

# ---- activate
spin_until(lambda: run_t() >= args.activate_at, 3600.0)
ok, msg = command(args.deactivate, "activate")
step("activate accepted", ok, msg=msg)
back = spin_until(lambda: S["states"][args.deactivate].status == "ACTIVE" and S["states"][args.deactivate].order_id,
                  900.0)
step("activated robot takes an order again", back, order=S["states"][args.deactivate].order_id,
     run_t=round(run_t(), 1))

# ---- the killed robot never moved
spin_until(lambda: run_t() >= args.end_at, 3600.0)
k = S["states"][args.kill]
moved = ((k.x - pos[0]) ** 2 + (k.y - pos[1]) ** 2) ** 0.5
step("killed robot stayed where it stopped", moved < 0.05, moved_m=round(moved, 3))
print(json.dumps({"ok": report["ok"]}))
sys.exit(0 if report["ok"] else 1)
