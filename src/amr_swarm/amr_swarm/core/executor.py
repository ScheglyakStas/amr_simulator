"""Plan executor of one robot (pure Python): turns a time-indexed plan into velocity and lift commands.

Timing: step k of the global clock runs from ``epoch_t0 + k * T`` to ``epoch_t0 + (k + 1) * T``. An action never
starts before its slot; it may start late (the robot is then *lagging*) when the ADG guard (``core.adg``) blocks it
or an earlier action overran. ``progress`` is the first step not yet completed; when the plan is used up the robot
idles and ``progress`` follows the clock (``next_free_step``), so a new plan starts at the next slot.

Per action (see ``core.trajectory``): WAIT holds until its slot ends; FWD / BACK follow a ``Line`` (consecutive
moves in the same direction chain at the cruise speed when the next step is already cleared by the guard); turns
follow the three-phase ``Turn``; LIFT_UP ramps the lift up, then requests ``pickup`` and completes when the request
succeeds; LIFT_DOWN requests ``release`` first, then ramps the lift down. A failed request aborts the rest of the plan
(the strategy replans).

Battery: moves and turns are charged when they complete. While the robot is in its home cell (not driving out of it)
it recharges by ``BatteryModel.charge_rate`` per second of the clock passed to ``update`` (sim time), up to 100 %;
a ``charged`` event marks reaching full.

Control: a Kanayama-style tracking controller on the axle pose, with feed-forward reference velocities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from .actions import MOVES, TURNS, Act, State
from .battery import BatteryModel
from .geometry import RobotGeometry, heading_yaw, rest_axle_offset
from .grid import Grid
from .plan import Plan
from .trajectory import Hold, Line, Profile, Turn, turn_phases


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class ExecConfig:
    step_time: float = 3.0
    margin: float = 0.25          # moves and turns end this long before their slot ends (time to settle)
    move_accel: float = 1.0       # [m/s^2], raised automatically when a profile needs more
    lift_time: float = 1.0        # lift ramp duration [s]
    lift_up: float = 0.04
    lift_ok: float = 0.035        # lift position counting as "up"
    lift_down_ok: float = 0.005
    pos_tol: float = 0.015        # a move / turn completes once within these tolerances (along the heading ...
    lat_tol: float = 0.05         # ... sideways: a stopped differential drive cannot correct this one ...
    yaw_tol: float = math.radians(1.5)
    settle_timeout: float = 1.5   # ... or this long after its reference ended (reported as a tracking event)
    service_timeout: float = 10.0
    kx: float = 2.0
    ky: float = 6.0
    kth: float = 4.0
    v_max: float = 2.0
    w_max: float = 3.0
    deadband_pos: float = 0.004
    deadband_yaw: float = math.radians(0.3)


@dataclass
class Event:
    kind: str     # step_done | pickup | release | picked | released | pickup_failed | release_failed | charged |
    #               tracking | battery_empty | aborted
    step: int
    data: dict = field(default_factory=dict)


@dataclass
class Output:
    v: float
    w: float
    lift: float
    ref: tuple[float, float, float]
    err_pos: float
    err_yaw: float
    events: list[Event]


@dataclass
class _Active:
    k: int
    act: Act
    start: State
    end: State
    t_start: float
    seg: object
    v_out: float = 0.0
    requested: bool = False
    t_request: float = 0.0
    lift_from: float = 0.0
    lift_to: float = 0.0
    t_lift: float | None = None  # start of the lift ramp


Guard = Callable[[int, tuple[int, ...]], "str | None"]


class Executor:
    def __init__(self, name: str, grid: Grid, geom: RobotGeometry, home: int, start: State,
                 battery: BatteryModel | None = None, cfg: ExecConfig | None = None, battery_level: float = 100.0):
        self.name, self.grid, self.geom, self.home = name, grid, geom, home
        self.batt = battery or BatteryModel()
        self.cfg = cfg or ExecConfig()
        self.battery = battery_level
        self.state = start               # logical state at `progress`
        self.plan: Plan | None = None
        self.plan_id = 0
        # (first step, order, purpose) of each part of the plan: a plan adopted at step t0 can serve another order
        # than the steps before t0 (e.g. a central round assigns the next order while the release is still ahead)
        self._segments: list[tuple[int, str, str]] = [(-10 ** 9, "", "IDLE")]
        self.progress = 0
        self.epoch_t0: float | None = None
        self.loaded = False
        self.lift_target = 0.0
        self.active: _Active | None = None
        self.blocked_by: str | None = None
        self._v_carry = 0.0
        self._service_result: tuple[bool, str] | None = None
        self.lag = 0.0
        self._pose = (0.0, 0.0, 0.0)
        self.killed = False
        self._t_charge: float | None = None  # time of the last charging update

    # ---- clock
    @property
    def T(self) -> float:
        return self.cfg.step_time

    def set_epoch(self, t0: float) -> None:
        self.epoch_t0 = t0

    def step_at(self, t: float) -> int:
        return int(math.floor((t - self.epoch_t0) / self.T + 1e-9))

    def slot(self, k: int) -> float:
        return self.epoch_t0 + k * self.T

    # ---- plans
    def remaining(self) -> int:
        """Actions left after the one being executed."""
        if self.plan is None:
            return 0
        return max(0, self.plan.t_end - self.next_free_step())

    def next_free_step(self) -> int:
        """First step a new plan may start at."""
        return self.active.k + 1 if self.active else self.progress

    def state_at(self, k: int) -> State:
        """Logical state at step ``k`` >= next_free_step() under the current plan."""
        if self.plan is not None and k >= self.plan.t0:
            return self.plan.state_at(k)
        return self.active.end if self.active else self.state

    def plan_start(self, k_now: int) -> tuple[int, State]:
        """Where a replacement plan computed now should start: (step, state) for ``adopt(..., wait_fill=True)``.

        On time this is ``next_free_step()``. A robot running late (its next free step lies in the past) is re-timed:
        the new plan starts at the next slot ``k_now + 1`` and the robot waits in place until then, so the new plan
        never refers to steps that the other robots have already left behind."""
        k0 = self.next_free_step()
        return max(k0, k_now + 1), (self.active.end if self.active else self.state)

    def adopt(self, plan: Plan, purpose: str = "", order_id: str = "", wait_fill: bool = False) -> tuple[bool, str]:
        """Replace everything from ``plan.t0`` on. The plan must start at or after ``next_free_step()`` from the
        state the robot will have reached then; the steps in between keep the current plan (or WAIT). With
        ``wait_fill`` the steps in between are WAITs instead (the plan then starts from the state at
        ``next_free_step()``, see ``plan_start``).

        The stored plan starts at the step being executed (or ``progress``), so other robots' ADG guards and the
        published path always include it."""
        k0 = self.next_free_step()
        if plan.t0 < k0:
            return False, f"plan starts at {plan.t0}, the robot is committed until {k0}"
        s0 = (self.active.end if self.active else self.state) if wait_fill else self.state_at(plan.t0)
        if plan.states[0] != s0:
            return False, f"plan starts in {plan.states[0]}, the robot will be in {s0} at step {plan.t0}"
        k_first = self.active.k if self.active else self.progress
        states = [self.active.start if self.active else self.state]
        acts: list[Act] = []
        fps: list[tuple[int, ...]] = []
        old = self.plan
        for k in range(k_first, plan.t0):
            if old is not None and old.t0 <= k < old.t_end and (k < k0 or not wait_fill):
                acts.append(old.action_at(k))
                fps.append(old.footprint_at(k))
                states.append(old.state_at(k + 1))
            else:
                acts.append(Act.WAIT)
                fps.append((states[-1].cell,))
                states.append(states[-1])
        self.plan = Plan(self.name, k_first, states[:-1] + plan.states, acts + plan.actions, fps + plan.footprints)
        self.plan_id += 1
        keep = [seg for seg in self._segments if seg[0] < plan.t0]
        k_cur = self._current_step()
        while len(keep) > 1 and keep[1][0] <= k_cur:  # drop parts that lie completely in the past
            keep.pop(0)
        self._segments = keep + [(plan.t0, order_id, purpose or keep[-1][2])]
        return True, "ok"

    def _current_step(self) -> int:
        return self.active.k if self.active else self.progress

    def _segment(self) -> tuple[int, str, str]:
        k = self._current_step()
        cur = self._segments[0]
        for seg in self._segments:
            if seg[0] <= k:
                cur = seg
            else:
                break
        return cur

    @property
    def order_id(self) -> str:
        """Order served by the step being executed (or the next one)."""
        return self._segment()[1]

    @property
    def purpose(self) -> str:
        return self._segment()[2]

    def order_at(self, k: int) -> str:
        cur = self._segments[0]
        for seg in self._segments:
            if seg[0] <= k:
                cur = seg
        return cur[1]

    def kill(self, k_now: int) -> None:
        """Simulated critical failure: drop the plan and the executing step, stand still for good (zero velocity,
        the lift stays where it is, so a carried pallet stays on the robot). The published plan becomes a stay
        at the robot's logical cell from ``k_now`` on."""
        if self.active is not None:
            self.state = self.active.start
            self.active = None
        self.progress = max(self.progress, k_now)
        self.plan = Plan.stay(self.name, self.progress, self.state)
        self.plan_id += 1
        self.blocked_by = None
        self.lag = 0.0
        self.killed = True

    @property
    def loaded_next(self) -> bool:
        """Load once the executing step is done: a pickup or release in progress counts as done (plans made now
        start after it)."""
        if self.active is not None and self.active.act == Act.LIFT_UP:
            return True
        if self.active is not None and self.active.act == Act.LIFT_DOWN:
            return False
        return self.loaded

    def abort(self) -> None:
        """Drop everything after the executing step."""
        if self.plan is not None:
            self.plan = self.plan.truncated(self.next_free_step())
            self.plan_id += 1

    # ---- poses
    def rest_pose(self, s: State) -> tuple[float, float, float]:
        cx, cy = self.grid.centre(s.cell)
        dx, dy = rest_axle_offset(self.geom, s.h)
        return cx + dx, cy + dy, heading_yaw(s.h)

    # ---- services (results are fed back by the node)
    def service_done(self, ok: bool, message: str) -> None:
        self._service_result = (ok, message)

    # ---- main update
    def update(self, t: float, pose: tuple[float, float, float], lift_q: float,
               guard: Guard | None = None) -> Output:
        events: list[Event] = []
        self._pose = pose
        if self.killed:
            return Output(0.0, 0.0, self.lift_target, tuple(pose), 0.0, 0.0, events)
        if self.epoch_t0 is None:
            ref = self.rest_pose(self.state)
            return self._control(pose, (*ref, 0.0, 0.0), events, hold=True)
        g = self.step_at(t)
        self._charge(t, events)
        if self.active:
            self._run(t, pose, lift_q, events)
        if not self.active:
            self._maybe_start(t, guard, events)
            if self.active:
                self._run(t, pose, lift_q, events)
        if not self.active and self.remaining() == 0 and (self.plan is None or self.progress >= self.plan.t_end):
            self.progress = max(self.progress, g + 1)  # idle: keep up with the clock
        # lag [steps]: how far the executing step runs past its slot's end, or how long a due step waits to start
        if self.active:
            self.lag = max(0.0, (t - self.slot(self.active.k + 1)) / self.T)
        elif self.plan is not None and self.progress < self.plan.t_end:
            self.lag = max(0.0, (t - self.slot(self.progress)) / self.T)
        else:
            self.lag = 0.0
        if self.active:
            ref = self.active.seg.sample(t - self.active.t_start)
            return self._control(pose, ref, events, hold=isinstance(self.active.seg, Hold))
        return self._control(pose, (*self.rest_pose(self.state), 0.0, 0.0), events, hold=True)

    def at_home(self) -> bool:
        """In the home cell and not driving out of it (waits, turns and lifts there keep charging)."""
        if self.active is not None:
            return self.active.start.cell == self.home and self.active.act not in MOVES
        return self.state.cell == self.home

    def _charge(self, t: float, events: list[Event]) -> None:
        last, self._t_charge = self._t_charge, t
        if last is None or self.battery >= self.batt.full or not self.at_home():
            return
        self.battery = self.batt.charged(self.battery, t - last)
        if self.battery >= self.batt.full:
            events.append(Event("charged", self._current_step(), {}))

    def _maybe_start(self, t: float, guard: Guard | None, events: list[Event]) -> None:
        p = self.plan
        if p is None:
            return
        i = self.progress - p.t0
        if not 0 <= i < len(p.actions):
            return
        if t < self.slot(self.progress) - 1e-6:
            return
        fp = p.footprints[i]
        who = guard(self.progress, fp) if guard else None
        if who:
            self.blocked_by = who
            return
        self.blocked_by = None
        act, s, s2 = p.actions[i], p.states[i], p.states[i + 1]
        a = _Active(self.progress, act, s, s2, t, None)
        T, cfg = self.T, self.cfg
        if act in MOVES:
            sign = 1.0 if act == Act.FWD else -1.0
            v_c = self.grid.cell_size / T
            nxt = i + 1 < len(p.actions) and p.actions[i + 1] == act
            if nxt and guard is not None and guard(self.progress + 1, p.footprints[i + 1]):
                nxt = False
            a.v_out = v_c if nxt else 0.0
            # chained moves end exactly at their slot's end (a late start must not push every later step back)
            dur = max(0.5 * T, self.slot(self.progress + 1) - t) if nxt else T - cfg.margin
            a.seg = Line(self.rest_pose(s), sign, Profile(self.grid.cell_size, dur, self._v_carry, a.v_out,
                                                          cfg.move_accel))
        elif act in TURNS:
            dyaw = math.pi / 2 if act == Act.TURN_L else -math.pi / 2
            d = -self.geom.centre_offset
            a.seg = Turn(self.grid.centre(s.cell), heading_yaw(s.h), dyaw, d, turn_phases(T - cfg.margin, d, dyaw))
            self._v_carry = 0.0
        else:
            a.seg = Hold(self.rest_pose(s), 0.0)
            self._v_carry = 0.0
            if act == Act.LIFT_UP:
                a.lift_from, a.lift_to, a.t_lift = self.lift_target, cfg.lift_up, t + 0.1
            elif act == Act.LIFT_DOWN:
                a.lift_from, a.lift_to = self.lift_target, 0.0  # ramp starts after the release succeeded
        self.active = a

    def _run(self, t: float, pose, lift_q: float, events: list[Event]) -> None:
        a, cfg = self.active, self.cfg
        tau = t - a.t_start
        if a.act == Act.WAIT:
            if t >= self.slot(a.k + 1) - 1e-6:
                self._complete(events)
            return
        if a.act in MOVES or a.act in TURNS:
            dur = a.seg.duration
            if tau < dur:
                return
            ex, ey, eyaw = self._errors(pose, (*a.seg.end, 0.0, 0.0))
            ep = math.hypot(ex, ey)
            if a.v_out > 0:  # chained: hand over at speed
                if ep > 3 * cfg.lat_tol:
                    events.append(Event("tracking", a.k, {"err": round(ep, 3)}))
                self._v_carry = a.v_out
                self._complete(events)
            elif abs(ex) < cfg.pos_tol and abs(ey) < cfg.lat_tol and abs(eyaw) < cfg.yaw_tol:
                self._v_carry = 0.0
                self._complete(events)
            elif tau > dur + cfg.settle_timeout:
                events.append(Event("tracking", a.k, {"err": round(ep, 3), "yaw_deg": round(math.degrees(eyaw), 2)}))
                self._v_carry = 0.0
                self._complete(events)
            return
        # lifts
        if a.act == Act.LIFT_UP and self.loaded and not a.requested:
            # already carrying a pallet (a plan made while the pickup was still running): nothing to pick up
            events.append(Event("skipped", a.k, {"act": "LIFT_UP", "reason": "already loaded"}))
            self._complete(events)
            return
        if a.act == Act.LIFT_UP:
            u = min(1.0, max(0.0, (t - a.t_lift) / cfg.lift_time))
            self.lift_target = a.lift_from + (a.lift_to - a.lift_from) * u
            if u >= 1.0 and lift_q >= cfg.lift_ok and not a.requested:
                a.requested, a.t_request = True, t
                self._service_result = None
                events.append(Event("pickup", a.k, {"order_id": self.order_id}))
            if a.requested:
                self._finish_service(t, events, "picked", "pickup_failed", loaded_after=True)
            return
        if a.act == Act.LIFT_DOWN:
            if not a.requested:
                a.requested, a.t_request = True, t
                self._service_result = None
                events.append(Event("release", a.k, {"order_id": self.order_id}))
                return
            if a.t_lift is None:
                self._finish_service(t, events, "released", "release_failed", loaded_after=False, complete=False)
                if self.active is a and self._service_result and self._service_result[0]:
                    a.t_lift = t
                return
            u = min(1.0, max(0.0, (t - a.t_lift) / cfg.lift_time))
            self.lift_target = a.lift_from + (a.lift_to - a.lift_from) * u
            if u >= 1.0 and lift_q <= cfg.lift_down_ok:
                self._complete(events)

    def _finish_service(self, t, events, ok_kind, fail_kind, loaded_after: bool, complete: bool = True) -> None:
        a = self.active
        res = self._service_result
        if res is None:
            if t - a.t_request > self.cfg.service_timeout:
                res = (False, "service timeout")
            else:
                return
        ok, msg = res
        if ok:
            self.loaded = loaded_after
            events.append(Event(ok_kind, a.k, {"order_id": self.order_id, "message": msg}))
            if complete:
                self._complete(events)
        else:
            events.append(Event(fail_kind, a.k, {"order_id": self.order_id, "message": msg}))
            if a.act == Act.LIFT_UP and not self.loaded:  # never drop a pallet we already carry
                self.lift_target = 0.0
            self._service_result = None
            self._complete(events)
            self.abort()
            events.append(Event("aborted", a.k, {"reason": fail_kind}))

    def _complete(self, events: list[Event]) -> None:
        a = self.active
        self.active = None
        self.state = a.end
        self.progress = a.k + 1
        cost = self.batt.action_cost(a.act)
        if cost:
            self.battery = max(0.0, self.battery - cost)
        ex, ey, eyaw = self._errors(self._pose, (*self.rest_pose(a.end), 0.0, 0.0))
        events.append(Event("step_done", a.k, {"act": a.act.name, "battery": round(self.battery, 2),
                                               "err": math.hypot(ex, ey), "yaw_err": abs(eyaw),
                                               "chained": a.v_out > 0}))
        if self.battery <= 0.0:
            events.append(Event("battery_empty", a.k, {}))
            self.abort()

    # ---- control
    def _errors(self, pose, ref) -> tuple[float, float, float]:
        x, y, yaw = pose
        dx, dy = ref[0] - x, ref[1] - y
        c, s = math.cos(yaw), math.sin(yaw)
        return c * dx + s * dy, -s * dx + c * dy, wrap(ref[2] - yaw)

    def _control(self, pose, ref, events, hold: bool) -> Output:
        cfg = self.cfg
        ex, ey, eth = self._errors(pose, ref)
        vr, wr = ref[3], ref[4]
        ep = math.hypot(ex, ey)
        if hold and ep < cfg.deadband_pos and abs(eth) < cfg.deadband_yaw:
            v = w = 0.0
        else:
            v = vr * math.cos(eth) + cfg.kx * ex
            w = wr + vr * cfg.ky * ey + cfg.kth * math.sin(eth)
        v = max(-cfg.v_max, min(cfg.v_max, v))
        w = max(-cfg.w_max, min(cfg.w_max, w))
        return Output(v, w, self.lift_target, tuple(ref[:3]), ep, eth, events)
