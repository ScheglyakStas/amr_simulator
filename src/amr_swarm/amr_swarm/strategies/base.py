"""Strategy interface: the robot agent calls ``tick()`` four times per second, ``on_event()`` for every executor
event and ``on_path()`` when another robot publishes a plan; a strategy decides which order to serve and gives the
agent plans (``agent.adopt``)."""

from __future__ import annotations


class Strategy:
    name = "base"

    def __init__(self, agent):
        self.agent = agent

    @property
    def mode(self) -> str:
        return self.agent.generic_mode()

    @property
    def priority(self) -> float:
        """Planning priority published with the plan (ADPP); 0 for strategies that do not use one."""
        return 0.0

    def tick(self) -> None:
        pass

    def on_event(self, ev) -> None:
        pass

    def on_path(self, agent: str) -> None:
        pass

    def on_status(self, old: str, new: str) -> None:
        """Operator command changed the robot's status (ACTIVE | DEACTIVATING | INACTIVE | KILLED)."""
        pass
