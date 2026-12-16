"""``solo``: the M3 test strategy, a single robot serving orders one by one (not a coordination algorithm).

When free (idle, or on its way home after a delivery) the robot claims the nearest OPEN order it can afford under the
reachability rule (``/orders/claim``, first come first served), plans pickup -> offload -> home with space-time A*
against the other robots' published plans (prioritized, without any further coordination), and executes it. With no
affordable order it goes home (and charges there). Several robots running ``solo`` do not coordinate their planning
moments, so their plans may conflict; the coordination algorithms come in M4.
"""

from __future__ import annotations

from .base import Strategy

FREE = ("IDLE", "RETURN", "HOME")


class Solo(Strategy):
    name = "solo"

    def __init__(self, agent):
        super().__init__(agent)
        self.phase = "IDLE"
        self.backoff_until = 0.0

    @property
    def mode(self) -> str:
        return self.phase

    def on_event(self, ev) -> None:
        a = self.agent
        if ev.kind == "picked":
            self.phase = "TO_OFFLOAD"
        elif ev.kind == "released":
            self.phase = "RETURN"
        elif ev.kind in ("pickup_failed", "release_failed"):
            a.log_warn(f"{ev.kind}: {ev.data.get('message')}")
            if ev.kind == "pickup_failed" and a.ex.order_id:
                a.publish_event(a.ex.order_id, "UNASSIGNED")
            self.phase = "IDLE"
            self.backoff_until = a.now() + 3 * a.ex.T
        elif ev.kind == "battery_empty":
            a.log_error("battery empty")
            self.phase = "IDLE"

    def tick(self) -> None:
        a = self.agent
        ex = a.ex
        if self.phase not in FREE or a.now() < self.backoff_until or a.busy():
            return
        if not a.active:  # deactivating / inactive: just go home
            if ex.state_at(ex.next_free_step()).cell != a.home and self.phase != "HOME":
                plan = a.plan_home()
                if plan is not None and a.adopt(plan, "HOME")[0]:
                    self.phase = "HOME"
            return
        if self.phase == "HOME" and ex.remaining() == 0:
            self.phase = "IDLE"
        t0 = ex.next_free_step()
        s0 = ex.state_at(t0)
        best = a.best_affordable_order(s0)
        if best is not None:
            order_id = best
            self.phase = "CLAIMING"

            def claimed(ok: bool, msg: str, order_id=order_id) -> None:
                if not ok:
                    self.phase = "IDLE"
                    return
                plan = a.plan_delivery(order_id)
                if plan is None or not a.adopt(plan, "DELIVER", order_id)[0]:
                    a.log_warn(f"could not plan delivery of {order_id}")
                    a.publish_event(order_id, "UNASSIGNED")
                    self.phase = "IDLE"
                    self.backoff_until = a.now() + 2 * ex.T
                    return
                self.phase = "TO_PICKUP"

            a.claim(order_id, claimed)
            return
        if s0.cell != a.home and self.phase != "HOME" and not (self.phase == "RETURN" and ex.remaining()):
            plan = a.plan_home()
            if plan is not None and a.adopt(plan, "HOME")[0]:
                self.phase = "HOME"
            else:
                self.backoff_until = a.now() + ex.T


    def on_status(self, old: str, new: str) -> None:
        a = self.agent
        if new == "DEACTIVATING" and not a.ex.loaded_next:
            if a.ex.order_id:
                a.publish_event(a.ex.order_id, "UNASSIGNED")
            self.phase, self.backoff_until = "IDLE", 0.0
