"""Coordination strategies plugged into the robot agent (``--algo``).

* ``cbs``  (centralized): the fleet_planner node assigns and plans everything, the agent follows (``central``);
* ``tpts`` (distributed): token passing with task swaps (``tpts``);
* ``cbba`` (distributed): consensus-based bundle auction + asynchronous decentralized prioritized planning
  (``cbba``);
* ``solo``: the M3 test strategy (first come first served, uncoordinated planning).
"""

from __future__ import annotations


def make(name: str, agent):
    if name == "solo":
        from .solo import Solo
        return Solo(agent)
    if name == "cbs":
        from .central import Central
        return Central(agent)
    if name == "tpts":
        from .tpts import Tpts
        return Tpts(agent)
    if name == "cbba":
        from .cbba import Cbba
        return Cbba(agent)
    raise ValueError(f"unknown strategy {name!r}")
