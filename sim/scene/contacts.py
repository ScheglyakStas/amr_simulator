"""PhysX contact monitor: the Isaac Sim counterpart of the mock sim's collision check.

A contact report (``PhysxContactReportAPI``, threshold 0) on every robot's chassis and lift link reports each new
touch. Classified and published on /sim/contacts (std_msgs/String, JSON) for the manager's ``contacts`` count:

* ``robot-robot``: two different robots (any of their links);
* ``robot-pallet``: a robot's chassis touches a pallet (its lift touching a pallet is how pickup works);
* ``robot-stand``: a robot touches a stand's posts or rails;
* ``robot-static``: a robot touches the warehouse (walls, racks, pillars; the floor is not counted).

PhysX reports a pair as soon as the shapes come within their contact offset (centimetres), so only pairs with a
contact point closer than ``touch`` (2 mm, negative = penetration) count. A pair is reported at most once per
``repeat`` seconds of sim time (contacts flicker while two bodies rest against each other).
"""

from __future__ import annotations

import json

FLOOR_WORDS = ("floor", "ground")


def classify(path: str) -> tuple[str, str, str]:
    """(kind, name, link) of a body path."""
    parts = path.split("/")
    if path.startswith("/World/Robots/") and len(parts) > 3:
        return "robot", parts[3], parts[4] if len(parts) > 4 else ""
    if path.startswith("/World/Pallets/") and len(parts) > 3:
        return "pallet", parts[3], ""
    if path.startswith("/World/Stands/") and len(parts) > 3:
        return "stand", parts[3], ""
    return "static", path, ""


class ContactMonitor:
    def __init__(self, stage, names: list[str], publish, now, log, repeat: float = 2.0, touch: float = 0.002):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysxSchema

        n_api = 0
        for n in names:
            for link in ("chassis", "lift"):
                prim = stage.GetPrimAtPath(f"/World/Robots/{n}/{link}")
                if prim and prim.IsValid():
                    api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
                    api.CreateThresholdAttr().Set(0.0)
                    n_api += 1
        self.publish, self.now, self.log, self.repeat, self.touch = publish, now, log, repeat, touch
        self.last: dict[tuple, float] = {}
        self.count = 0
        self.by_kind: dict[str, int] = {}
        self._unknown_static: set[str] = set()
        self._sub = get_physx_simulation_interface().subscribe_contact_report_events(self._on_contacts)
        log(f"contact monitor on {n_api} robot links")

    def _on_contacts(self, headers, data) -> None:
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools

        for h in headers:
            if h.type not in (ContactEventType.CONTACT_FOUND, ContactEventType.CONTACT_PERSIST):
                continue
            pts = data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]
            sep = min((d.separation for d in pts), default=1.0)
            if sep > self.touch:
                continue
            a = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
            b = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            ka, kb = classify(a), classify(b)
            if ka[0] != "robot":
                ka, kb, a, b = kb, ka, b, a
            if ka[0] != "robot":
                continue
            kind = None
            if kb[0] == "robot" and kb[1] != ka[1]:
                kind = "robot-robot"
            elif kb[0] == "pallet" and ka[2] != "lift":
                kind = "robot-pallet"
            elif kb[0] == "stand":
                kind = "robot-stand"
            elif kb[0] == "static" and not any(w in b.lower() for w in FLOOR_WORDS):
                kind = "robot-static"
            if kind is None:
                continue
            t = self.now()
            key = (kind, a, b)
            if t - self.last.get(key, -1e9) < self.repeat:
                continue
            self.last[key] = t
            self.count += 1
            self.by_kind[kind] = self.by_kind.get(kind, 0) + 1
            self.log(f"CONTACT {kind}: {a} / {b} at t={t:.2f} (separation {sep * 1000:.1f} mm)")
            self.publish(json.dumps({"t": round(t, 3), "kind": kind, "a": a, "b": b, "sep": round(sep, 4)}))

    def close(self) -> None:
        self._sub = None
