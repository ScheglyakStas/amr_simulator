"""fleet_monitor: the operator window of the demo (PyQt5), a ROS node of its own (works with Isaac Sim and the mock).

    python3 -m amr_swarm.nodes.fleet_monitor --ros-args -p use_sim_time:=true

Left: general statistics (algorithm, time elapsed, pallets delivered) and a scrollable list of the robots in
numerical order, each with its status, battery and two buttons: **Deactivate** (drop the current task, drive home,
become inactive there; greyed out while the robot carries a pallet) / **Activate** (back to work) and **Kill**
(simulated critical failure: the robot stops for good and becomes an obstacle).

Right: the 2D map the robots move on: the navigation grid with inaccessible cells darkened (static obstacles,
including killed robots), robots as yellow rectangles with a black front triangle and their number, pallets (on
stands, delivered on offload stands, carried on a robot, with the robot's triangle and number drawn over it) and
every robot's planned path.

Inputs: /warehouse/grid, /fleet/epoch, /fleet/state, /fleet/paths, /orders. Commands go to /<robot>/command.
Parameters: ``screenshot_dir`` / ``screenshot_every`` (s wall): save window captures (for checks; with
QT_QPA_PLATFORM=offscreen no display is needed).
"""

from __future__ import annotations

import math
import signal
import sys
import time
from pathlib import Path

import rclpy
from amr_swarm_interfaces.msg import Epoch, GridInfo, OrderArray, Plan as PlanMsg, RobotState
from amr_swarm_interfaces.srv import RobotCommand
from PyQt5 import QtCore, QtGui, QtWidgets
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from ..colors import robot_color
from ..config import load_measured, robot_geometry, workspace
from ..core.actions import ORDER_STAND_YAW, Act
from ..core.geometry import footprint_corners
from ..ros_conv import latched_qos, msg_to_grid, msg_to_plan

FLOOR = QtGui.QColor(66, 88, 108)          # close to the warehouse floor in Isaac Sim
BLOCKED = QtGui.QColor(28, 33, 40)         # inaccessible cells
GRID_LINE = QtGui.QColor(88, 112, 134)
OUTSIDE = QtGui.QColor(18, 20, 24)
ROBOT = QtGui.QColor(242, 196, 0)
ROBOT_EDGE = QtGui.QColor(120, 95, 0)
PALLET = QtGui.QColor(176, 128, 76)
PALLET_DARK = QtGui.QColor(112, 78, 42)
STAND = QtGui.QColor(240, 150, 20)

ALGO_NAMES = {"cbs": "CBS (centralized)", "tpts": "TPTS (distributed, token passing)",
              "cbba": "CBBA + ADPP (distributed, auction)", "solo": "solo (test strategy)"}
MODE_TEXT = {"IDLE": "idle", "HOME": "going home", "TO_PICKUP": "to pickup", "TO_OFFLOAD": "carrying",
             "BLOCKED": "waiting", "PARK": "stopping", "DELIVER": "delivering", "WAIT": "waiting",
             "INACTIVE": "inactive", "KILLED": "KILLED"}


def order_number(order_id: str) -> str:
    """'o0002' -> '2' (the manager numbers orders o0000, o0001, ...)."""
    digits = order_id.lstrip("o")
    return str(int(digits)) if digits.isdigit() else order_id


class MonitorNode(Node):
    def __init__(self):
        super().__init__("fleet_monitor")
        self.grid = None
        self.names: list[str] = []
        self.epoch: Epoch | None = None
        self.states: dict[str, RobotState] = {}
        self.plans: dict = {}
        self.orders: dict = {}
        self.cmd_clients: dict = {}
        self.create_subscription(GridInfo, "/warehouse/grid", self._on_grid, latched_qos())
        self.create_subscription(Epoch, "/fleet/epoch", lambda m: setattr(self, "epoch", m), latched_qos())
        self.create_subscription(RobotState, "/fleet/state", self._on_state, 200)
        self.create_subscription(PlanMsg, "/fleet/paths", self._on_plan, QoSProfile(
            depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(OrderArray, "/orders", lambda m: setattr(
            self, "orders", {o.id: o for o in m.orders}), latched_qos())
        self.shot_dir = self.declare_parameter("screenshot_dir", "").value
        self.shot_every = float(self.declare_parameter("screenshot_every", 10.0).value)

    def _on_grid(self, m: GridInfo) -> None:
        if self.grid is None:
            self.grid, self.names, _ = msg_to_grid(m)
            for n in self.names:
                self.cmd_clients[n] = self.create_client(RobotCommand, f"/{n}/command")

    def _on_state(self, m: RobotState) -> None:
        self.states[m.name] = m

    def _on_plan(self, m: PlanMsg) -> None:
        self.plans[m.agent] = msg_to_plan(m)

    def sim_time(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def command(self, robot: str, cmd: str, done) -> None:
        cli = self.cmd_clients.get(robot)
        if cli is None or not cli.service_is_ready():
            done(False, f"{robot}: command service not available")
            return
        fut = cli.call_async(RobotCommand.Request(command=cmd))
        fut.add_done_callback(lambda f: done(bool(f.result().ok), f"{robot} {cmd}: {f.result().message}")
                              if f.result() is not None else done(False, f"{robot} {cmd}: no response"))


# ------------------------------------------------------------------------------------------------- map
class MapView(QtWidgets.QWidget):
    def __init__(self, node: MonitorNode, geom):
        super().__init__()
        self.node, self.geom = node, geom
        self.setMinimumSize(500, 500)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setToolTip("mouse wheel: zoom, drag: pan, double click: fit")
        self.zoom, self.pan = 1.0, QtCore.QPointF(0.0, 0.0)
        self._drag = None

    # world (x, y) -> widget pixels: fitted with a margin (y up), then the user's zoom and pan
    def _fit(self):
        g = self.node.grid
        w, h = self.width(), self.height()
        gw, gh = g.cols * g.cell_size, g.rows * g.cell_size
        s0 = min((w - 20) / gw, (h - 20) / gh)
        s = s0 * self.zoom
        ox = w / 2 + self.pan.x() - s * (g.origin[0] + gw / 2)
        oy = h / 2 + self.pan.y() + s * (g.origin[1] + gh / 2)
        return s, ox, oy

    def wheelEvent(self, ev) -> None:  # noqa: N802 (Qt): zoom around the cursor
        if self.node.grid is None:
            return
        f = 1.25 if ev.angleDelta().y() > 0 else 0.8
        new = max(1.0, min(12.0, self.zoom * f))
        f = new / self.zoom
        c = QtCore.QPointF(self.width() / 2, self.height() / 2) + self.pan
        self.pan += (ev.pos() - c) * (1 - f)
        self.zoom = new
        if new == 1.0:
            self.pan = QtCore.QPointF(0.0, 0.0)
        self.update()

    def mousePressEvent(self, ev) -> None:  # noqa: N802 (Qt)
        self._drag = (ev.pos(), QtCore.QPointF(self.pan))

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802 (Qt)
        if self._drag is not None:
            self.pan = self._drag[1] + (ev.pos() - self._drag[0])
            self.update()

    def mouseReleaseEvent(self, ev) -> None:  # noqa: N802 (Qt)
        self._drag = None

    def mouseDoubleClickEvent(self, ev) -> None:  # noqa: N802 (Qt)
        self.zoom, self.pan = 1.0, QtCore.QPointF(0.0, 0.0)
        self.update()

    def paintEvent(self, _ev) -> None:  # noqa: N802 (Qt)
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), OUTSIDE)
        node = self.node
        g = node.grid
        if g is None:
            p.setPen(QtGui.QColor(200, 200, 200))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "waiting for /warehouse/grid ...")
            return
        s, ox, oy = self._fit()
        self.s, self.ox, self.oy = s, ox, oy
        cs = g.cell_size
        dead = {int(c) for st in node.states.values() if st.status == "KILLED" for c in st.blocked_cells}
        # cells
        for r in range(g.rows):
            for c in range(g.cols):
                x0, y0 = g.origin[0] + c * cs, g.origin[1] + r * cs
                rect = QtCore.QRectF(ox + s * x0, oy - s * (y0 + cs), s * cs, s * cs)
                free = g.accessible[r, c] and g.index(c, r) not in dead
                p.fillRect(rect, FLOOR if free else BLOCKED)
        p.setPen(QtGui.QPen(GRID_LINE, 1))
        for r in range(g.rows + 1):
            y = oy - s * (g.origin[1] + r * cs)
            p.drawLine(QtCore.QPointF(ox + s * g.origin[0], y), QtCore.QPointF(ox + s * (g.origin[0] + g.cols * cs), y))
        for c in range(g.cols + 1):
            x = ox + s * (g.origin[0] + c * cs)
            p.drawLine(QtCore.QPointF(x, oy - s * g.origin[1]), QtCore.QPointF(x, oy - s * (g.origin[1] + g.rows * cs)))
        # offload stands (always there) and order stands
        for cell in g.offloads[:len(node.names)]:
            self._stand(p, *g.centre(cell), 0.0)
        for o in node.orders.values():
            if o.state in ("OPEN", "ASSIGNED"):
                self._stand(p, *g.centre(int(o.cell)), ORDER_STAND_YAW)
        # pallets on stands: waiting orders and delivered ones (on the robot's offload stand)
        for o in node.orders.values():
            if o.state in ("OPEN", "ASSIGNED"):
                self._pallet(p, *g.centre(int(o.cell)), ORDER_STAND_YAW)
            elif o.state == "DELIVERED" and o.robot in node.names:
                self._pallet(p, *g.centre(g.offloads[node.names.index(o.robot)]), 0.0)
        # paths, under the robots
        for i, n in enumerate(node.names):
            self._path(p, i, n)
        for i, n in enumerate(node.names):
            st = node.states.get(n)
            if st is not None:
                self._robot(p, i, st)
        p.end()

    def _pt(self, x: float, y: float) -> QtCore.QPointF:
        return QtCore.QPointF(self.ox + self.s * x, self.oy - self.s * y)

    def _poly(self, corners) -> QtGui.QPolygonF:
        return QtGui.QPolygonF([self._pt(x, y) for x, y in corners])

    def _stand(self, p, cx, cy, yaw) -> None:
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(STAND)
        r = max(1.5, 0.04 * self.s)
        c, s_ = math.cos(yaw), math.sin(yaw)
        for sx in (-0.68, 0.68):
            for sy in (-0.43, 0.43):
                p.drawEllipse(self._pt(cx + c * sx - s_ * sy, cy + s_ * sx + c * sy), r, r)

    def _pallet(self, p, cx, cy, yaw) -> None:
        lx, ly = 0.608, 0.403
        p.setPen(QtGui.QPen(PALLET_DARK, 1))
        p.setBrush(PALLET)
        p.drawPolygon(self._poly(footprint_corners((-lx, lx, -ly, ly), (cx, cy, yaw))))
        p.setPen(QtGui.QPen(PALLET_DARK, max(1.0, 0.03 * self.s)))
        c, s_ = math.cos(yaw), math.sin(yaw)
        for k in (-0.45, -0.15, 0.15, 0.45):  # deck boards across the long side
            a = (cx + c * k * lx * 2 - s_ * (-ly), cy + s_ * k * lx * 2 + c * (-ly))
            b = (cx + c * k * lx * 2 - s_ * ly, cy + s_ * k * lx * 2 + c * ly)
            p.drawLine(self._pt(*a), self._pt(*b))

    def _path(self, p, i: int, name: str) -> None:
        st, plan = self.node.states.get(name), self.node.plans.get(name)
        if st is None or plan is None or st.status == "KILLED":
            return
        g = self.node.grid
        first = int(st.executing) if st.executing >= 0 else int(st.progress)
        if first >= plan.t_end:
            return
        co = self.geom.centre_offset
        pts = [self._pt(st.x + co * math.cos(st.yaw), st.y + co * math.sin(st.yaw))]
        prev = None
        for t in range(first + 1, plan.t_end + 1):  # only to the next waypoint: pickup, offload or home
            cell = plan.state_at(t).cell
            if cell != prev:
                pts.append(self._pt(*g.centre(cell)))
                prev = cell
            if t < plan.t_end and plan.action_at(t) in (Act.LIFT_UP, Act.LIFT_DOWN):
                break
        if len(pts) < 2:
            return
        col = QtGui.QColor.fromRgbF(*robot_color(i), 0.85)
        p.setPen(QtGui.QPen(col, max(2.0, 0.07 * self.s), QtCore.Qt.SolidLine, QtCore.Qt.RoundCap,
                            QtCore.Qt.RoundJoin))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawPolyline(QtGui.QPolygonF(pts))
        p.setBrush(col)
        p.setPen(QtCore.Qt.NoPen)
        r = max(3.0, 0.12 * self.s)
        p.drawEllipse(pts[-1], r, r)

    def _robot(self, p, i: int, st: RobotState) -> None:
        g = self.geom
        pose = (st.x, st.y, st.yaw)
        killed = st.status == "KILLED"
        p.setOpacity(0.55 if st.status == "INACTIVE" else 1.0)
        body = footprint_corners((g.body_x[0], g.body_x[1], g.body_y[0], g.body_y[1]), pose)
        p.setPen(QtGui.QPen(ROBOT_EDGE, 1))
        p.setBrush(ROBOT if not killed else QtGui.QColor(150, 128, 60))
        p.drawPolygon(self._poly(body))
        c, s_ = math.cos(st.yaw), math.sin(st.yaw)
        # carried pallet on the lift (centred on the lift plate)
        if st.loaded:
            lc = 0.5 * (g.pallet_x[0] + g.pallet_x[1])
            self._pallet(p, st.x + c * lc, st.y + s_ * lc, st.yaw)
        # front triangle and number
        fx = g.body_x[1] - 0.06
        tri = [(fx, 0.0), (fx - 0.30, 0.17), (fx - 0.30, -0.17)]
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(0, 0, 0))
        p.drawPolygon(self._poly([(st.x + c * x - s_ * y, st.y + s_ * x + c * y) for x, y in tri]))
        mid = 0.5 * (g.body_x[0] + g.body_x[1]) - 0.12
        ctr = self._pt(st.x + c * mid, st.y + s_ * mid)
        font = p.font()
        font.setBold(True)
        font.setPixelSize(int(max(10, 0.45 * self.s)))
        p.setFont(font)
        p.setPen(QtGui.QColor(0, 0, 0))
        text = st.name.lstrip("r")
        p.drawText(QtCore.QRectF(ctr.x() - 30, ctr.y() - 15, 60, 30), QtCore.Qt.AlignCenter, text)
        if killed:  # a red cross over a robot out of service
            p.setPen(QtGui.QPen(QtGui.QColor(220, 30, 30), max(2.0, 0.08 * self.s)))
            p.drawLine(self._pt(*body[0]), self._pt(*body[2]))
            p.drawLine(self._pt(*body[1]), self._pt(*body[3]))
        p.setOpacity(1.0)


# ------------------------------------------------------------------------------------------------- robot list
_PICTURE: QtGui.QPixmap | None = None


def robot_picture(height: int) -> QtGui.QPixmap | None:
    """The iw.hub render (assets/iwhub.png, made by sim/tools/render_robot.py), scaled; None if missing."""
    global _PICTURE
    if _PICTURE is None:
        path = workspace() / "assets" / "iwhub.png"
        _PICTURE = QtGui.QPixmap(str(path)) if path.exists() else QtGui.QPixmap()
    if _PICTURE.isNull():
        return None
    return _PICTURE.scaledToHeight(height, QtCore.Qt.SmoothTransformation)


class RobotRow(QtWidgets.QFrame):
    def __init__(self, name: str, color, on_command):
        super().__init__()
        self.name = name
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        lay = QtWidgets.QGridLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setHorizontalSpacing(6)
        lay.setVerticalSpacing(2)
        swatch = QtWidgets.QLabel()
        swatch.setFixedWidth(10)
        r, g, b = (int(255 * v) for v in color)
        swatch.setStyleSheet(f"background: rgb({r},{g},{b}); border-radius: 2px;")  # = its path colour on the map
        self.title = QtWidgets.QLabel(f"<b>Robot {name.lstrip('r')}</b>")
        self.status = QtWidgets.QLabel("-")
        self.status.setMinimumWidth(120)
        self.battery = QtWidgets.QProgressBar()
        self.battery.setRange(0, 100)
        self.battery.setFormat("%p %")
        self.battery.setFixedHeight(16)
        self.btn_toggle = QtWidgets.QPushButton("Deactivate")
        self.btn_kill = QtWidgets.QPushButton("Kill")
        self.btn_kill.setStyleSheet("QPushButton:enabled { color: #b00000; font-weight: bold; }")
        for b in (self.btn_toggle, self.btn_kill):
            b.setFixedWidth(84)
        self.btn_toggle.clicked.connect(lambda: on_command(self.name, self.btn_toggle.text().lower()))
        self.btn_kill.clicked.connect(lambda: on_command(self.name, "kill"))
        self.picture = QtWidgets.QLabel()
        self.picture.setAlignment(QtCore.Qt.AlignCenter)
        pix = robot_picture(64)
        if pix is not None:
            self.picture.setPixmap(pix)
        self.picture.setMinimumHeight(68)
        lay.addWidget(swatch, 0, 0, 3, 1)
        lay.addWidget(self.title, 0, 1)
        lay.addWidget(self.status, 0, 2)
        lay.addWidget(self.btn_toggle, 0, 3)
        lay.addWidget(self.picture, 1, 1, 1, 2)
        lay.addWidget(self.btn_kill, 1, 3, QtCore.Qt.AlignTop)
        lay.addWidget(self.battery, 2, 1, 1, 2)

    def update_from(self, st: RobotState | None) -> None:
        if st is None:
            return
        status = st.status or "ACTIVE"
        if status == "KILLED":
            text = "KILLED"
        elif status == "INACTIVE":
            text = "inactive"
        elif status == "DEACTIVATING":
            text = "deactivating: going home"
        else:
            text = MODE_TEXT.get(st.mode, st.mode.lower())
            if st.order_id and st.mode in ("TO_PICKUP", "TO_OFFLOAD", "DELIVER", "BLOCKED"):
                text += f" order {order_number(st.order_id)}"
        self.status.setText(text)
        self.status.setStyleSheet("color: #d02020; font-weight: bold;" if status == "KILLED" else "")
        b = int(round(st.battery))
        self.battery.setValue(b)
        chunk = "#c03030" if b < 20 else ("#d0a020" if b < 50 else "#3a9a3a")
        self.battery.setStyleSheet(f"QProgressBar::chunk {{ background: {chunk}; }} QProgressBar {{ text-align: "
                                   "center; }")
        inactive = status in ("INACTIVE", "DEACTIVATING")
        self.btn_toggle.setText("Activate" if inactive else "Deactivate")
        self.btn_toggle.setEnabled(status != "KILLED" and (inactive or not st.loaded))
        self.btn_toggle.setToolTip("carrying a pallet: it has to deliver it first" if st.loaded and not inactive
                                   else "")
        self.btn_kill.setEnabled(status != "KILLED")


class MonitorWindow(QtWidgets.QMainWindow):
    def __init__(self, node: MonitorNode):
        super().__init__()
        self.node = node
        self.setWindowTitle("AMR swarm - fleet monitor")
        self.resize(1500, 950)
        geom = robot_geometry(load_measured(workspace()))
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        h = QtWidgets.QHBoxLayout(central)
        left = QtWidgets.QVBoxLayout()
        h.addLayout(left, 0)
        self.map = MapView(node, geom)
        h.addWidget(self.map, 1)
        # general statistics
        box = QtWidgets.QGroupBox("Run")
        form = QtWidgets.QFormLayout(box)
        self.l_algo = QtWidgets.QLabel("-")
        self.l_algo.setStyleSheet("font-weight: bold;")
        self.l_time = QtWidgets.QLabel("-")
        self.l_delivered = QtWidgets.QLabel("-")
        form.addRow("Algorithm:", self.l_algo)
        form.addRow("Time elapsed:", self.l_time)
        form.addRow("Pallets delivered:", self.l_delivered)
        box.setFixedWidth(400)
        left.addWidget(box)
        # robot list
        self.list_widget = QtWidgets.QWidget()
        self.list_layout = QtWidgets.QVBoxLayout(self.list_widget)
        self.list_layout.setSpacing(4)
        self.list_layout.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.list_widget)
        scroll.setFixedWidth(400)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        left.addWidget(scroll, 1)
        self.rows: dict[str, RobotRow] = {}
        self.statusBar().showMessage("waiting for the fleet ...")
        self._last_shot = time.monotonic()
        t = QtCore.QTimer(self)
        t.timeout.connect(self._refresh)
        t.start(100)

    def _command(self, robot: str, cmd: str) -> None:
        self.statusBar().showMessage(f"{robot}: {cmd} ...")
        self.node.command(robot, cmd, lambda ok, msg: self.statusBar().showMessage(msg if ok else "FAILED: " + msg))

    def _refresh(self) -> None:
        node = self.node
        if node.names and not self.rows:
            for i, n in enumerate(node.names):  # numerical order (r0, r1, ... as indexed by the grid)
                row = RobotRow(n, robot_color(i), self._command)
                self.rows[n] = row
                self.list_layout.insertWidget(self.list_layout.count() - 1, row)
        e = node.epoch
        if e is not None and self.statusBar().currentMessage().startswith("waiting"):
            self.statusBar().showMessage("running  (map: mouse wheel to zoom, drag to pan, double click to fit)")
        if e is not None:
            self.l_algo.setText(ALGO_NAMES.get(e.algo, e.algo or "-"))
            el = max(0.0, node.sim_time() - e.t0)
            self.l_time.setText(f"{int(el // 60):d}:{int(el % 60):02d}  ({el:.0f} s sim time)")
        delivered = sum(1 for o in node.orders.values() if o.state in ("DELIVERED", "CLEARED"))
        lost = sum(1 for o in node.orders.values() if o.state == "LOST")
        self.l_delivered.setText(f"{delivered}" + (f"   (lost: {lost})" if lost else ""))
        for n, row in self.rows.items():
            row.update_from(node.states.get(n))
        self.map.update()
        if node.shot_dir and time.monotonic() - self._last_shot >= node.shot_every:
            self._last_shot = time.monotonic()
            Path(node.shot_dir).mkdir(parents=True, exist_ok=True)
            self.grab().save(str(Path(node.shot_dir) / f"monitor_{int(node.sim_time()):05d}.png"))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MonitorNode()
    app = QtWidgets.QApplication(sys.argv[:1])
    win = MonitorWindow(node)
    win.show()

    def spin() -> None:
        for _ in range(50):  # drain pending callbacks without blocking the UI
            if not rclpy.ok():
                app.quit()
                return
            try:
                rclpy.spin_once(node, timeout_sec=0.0)
            except Exception:  # noqa: BLE001  (shutdown)
                app.quit()
                return

    timer = QtCore.QTimer()
    timer.timeout.connect(spin)
    timer.start(20)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    try:
        app.exec_()
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
