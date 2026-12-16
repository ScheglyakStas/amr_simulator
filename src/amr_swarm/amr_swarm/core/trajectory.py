"""Reference trajectories of the robot origin (drive axle) for one grid action (pure Python).

A segment is sampled at a local time ``tau`` (seconds since the action started) and returns the reference pose and
the feed-forward velocities ``(x, y, yaw, v, w)``. Poses are axle poses; at rest the robot's geometric centre is on
the cell centre, i.e. the axle is ``-centre_offset`` ahead of it along the heading.

* ``Hold``: stay at a pose.
* ``Line``: a straight move of ``dist`` along the heading (``sign`` +1 FWD, -1 BACK) with a trapezoidal speed profile
  between entry and exit speeds ``v_in`` / ``v_out`` (consecutive moves in the same direction chain at the cruise
  speed ``cell / step_time`` instead of stopping in every cell).
* ``Turn``: the three-phase turn on the spot: back up until the axle is over the cell centre, rotate 90 degrees,
  drive forward until the geometric centre is back on the cell centre; each phase has a symmetric trapezoidal
  profile (one third accelerating, one third cruising, one third braking).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    """Distance ``dist`` in ``duration`` from speed ``v_in`` to ``v_out`` with a trapezoid of acceleration ``accel``
    (raised as needed to make the profile feasible)."""

    dist: float
    duration: float
    v_in: float = 0.0
    v_out: float = 0.0
    accel: float = 1.0

    def __post_init__(self):
        a = max(self.accel, 1e-6)
        for _ in range(60):
            v = self._peak(a)
            if v is not None:
                break
            a *= 1.25
        else:
            raise ValueError(f"infeasible profile {self}")
        object.__setattr__(self, "_a", a)
        object.__setattr__(self, "_v", v)
        object.__setattr__(self, "_t1", abs(v - self.v_in) / a)
        object.__setattr__(self, "_t2", self.duration - abs(v - self.v_out) / a)

    def _dist(self, v: float, a: float) -> float | None:
        """Distance covered with cruise speed v (ramps of acceleration a at both ends), None if they don't fit."""
        t1, t3 = abs(v - self.v_in) / a, abs(v - self.v_out) / a
        tc = self.duration - t1 - t3
        if tc < -1e-12:
            return None
        return 0.5 * (self.v_in + v) * t1 + v * tc + 0.5 * (v + self.v_out) * t3

    def _peak(self, a: float) -> float | None:
        """Cruise speed v >= 0 such that v_in -> v -> v_out covers dist in duration (any order of the speeds)."""
        if self.duration <= 0:
            return None
        hi = max(self.v_in, self.v_out, 2.0 * self.dist / self.duration) + a * self.duration
        n = 400
        vs = [hi * i / n for i in range(n + 1)]
        prev_v, prev_f = None, None
        for v in vs:
            d = self._dist(v, a)
            f = None if d is None else d - self.dist
            if f is not None and abs(f) < 1e-12:
                return v
            if f is not None and prev_f is not None and (prev_f < 0) != (f < 0):
                lo_v, hi_v, lo_f = prev_v, v, prev_f
                for _ in range(80):  # bisection
                    mid = 0.5 * (lo_v + hi_v)
                    fm = self._dist(mid, a) - self.dist
                    if (fm < 0) == (lo_f < 0):
                        lo_v, lo_f = mid, fm
                    else:
                        hi_v = mid
                return 0.5 * (lo_v + hi_v)
            if f is not None:
                prev_v, prev_f = v, f
        return None

    def sample(self, tau: float) -> tuple[float, float]:
        """(distance, speed) at local time tau (clamped to [0, duration])."""
        tau = min(max(tau, 0.0), self.duration)
        a, v, t1, t2 = self._a, self._v, self._t1, self._t2
        s1_dir = 1.0 if v >= self.v_in else -1.0
        if tau <= t1:
            sp = self.v_in + s1_dir * a * tau
            return self.v_in * tau + 0.5 * s1_dir * a * tau * tau, sp
        s1 = self.v_in * t1 + 0.5 * s1_dir * a * t1 * t1
        if tau <= t2:
            return s1 + v * (tau - t1), v
        s2 = s1 + v * (t2 - t1)
        d = tau - t2
        s3_dir = 1.0 if self.v_out >= v else -1.0
        return s2 + v * d + 0.5 * s3_dir * a * d * d, v + s3_dir * a * d

    @property
    def peak(self) -> float:
        return self._v

    @property
    def accel_used(self) -> float:
        return self._a


def thirds(dist: float, duration: float) -> Profile:
    """Symmetric rest-to-rest trapezoid: a third accelerating, a third cruising, a third braking."""
    return Profile(dist, duration, 0.0, 0.0, accel=4.5 * dist / max(duration * duration, 1e-9))


Ref = tuple[float, float, float, float, float]  # x, y, yaw, v, w


@dataclass(frozen=True)
class Hold:
    pose: tuple[float, float, float]
    duration: float = 0.0

    def sample(self, tau: float) -> Ref:
        return (*self.pose, 0.0, 0.0)

    @property
    def end(self) -> tuple[float, float, float]:
        return self.pose


@dataclass(frozen=True)
class Line:
    start: tuple[float, float, float]
    sign: float
    profile: Profile

    @property
    def duration(self) -> float:
        return self.profile.duration

    def sample(self, tau: float) -> Ref:
        s, v = self.profile.sample(tau)
        x, y, yaw = self.start
        return (x + self.sign * s * math.cos(yaw), y + self.sign * s * math.sin(yaw), yaw, self.sign * v, 0.0)

    @property
    def end(self) -> tuple[float, float, float]:
        return self.sample(self.duration)[:3]


@dataclass(frozen=True)
class Turn:
    """``centre``: the cell centre; ``yaw0`` start heading angle; ``dyaw`` +-pi/2; ``d`` axle-to-centre distance."""

    centre: tuple[float, float]
    yaw0: float
    dyaw: float
    d: float
    phases: tuple[float, float, float]  # durations: back, rotate, forward

    @property
    def duration(self) -> float:
        return sum(self.phases)

    def sample(self, tau: float) -> Ref:
        cx, cy = self.centre
        tb, tr, tf = self.phases
        if tau <= tb:  # back up: axle from centre + d (along yaw0) to the centre
            s, v = thirds(self.d, tb).sample(tau)
            r = self.d - s
            return (cx + r * math.cos(self.yaw0), cy + r * math.sin(self.yaw0), self.yaw0, -v, 0.0)
        if tau <= tb + tr:
            s, v = thirds(abs(self.dyaw), tr).sample(tau - tb)
            sg = math.copysign(1.0, self.dyaw)
            return (cx, cy, self.yaw0 + sg * s, 0.0, sg * v)
        y1 = self.yaw0 + self.dyaw
        s, v = thirds(self.d, tf).sample(tau - tb - tr)
        return (cx + s * math.cos(y1), cy + s * math.sin(y1), y1, v, 0.0)

    @property
    def end(self) -> tuple[float, float, float]:
        return self.sample(self.duration)[:3]


def turn_phases(total: float, d: float, dyaw: float) -> tuple[float, float, float]:
    """Split a turn's duration so the translation and rotation phases need about the same peak acceleration
    (a = 4.5 d / t^2 per phase; with one metre ~ one radian this gives t_rot / t_trans = sqrt(dyaw / d))."""
    r = math.sqrt(abs(dyaw) / max(d, 1e-6))
    tt = total / (2 + r)
    return tt, total - 2 * tt, tt
