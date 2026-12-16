"""Locating and loading the demo configuration (config/demo.yaml, config/measured.yaml, out/grid.json)."""

from __future__ import annotations

import os
from pathlib import Path

import yaml


def workspace() -> Path:
    """The amr_simulator root: $AMR_SWARM_WS, else the first parent of this file (symlink install) or of the
    current directory that holds config/demo.yaml."""
    env = os.environ.get("AMR_SWARM_WS")
    if env:
        return Path(env)
    for base in (Path(__file__).resolve(), Path.cwd().resolve()):
        for p in (base, *base.parents):
            if (p / "config" / "demo.yaml").exists():
                return p
    raise FileNotFoundError("amr_simulator root (with config/demo.yaml) not found: set AMR_SWARM_WS")


def load_demo(ws: Path | None = None) -> dict:
    ws = ws or workspace()
    return yaml.safe_load((ws / "config" / "demo.yaml").read_text())


def load_measured(ws: Path | None = None) -> dict:
    ws = ws or workspace()
    return yaml.safe_load((ws / "config" / "measured.yaml").read_text())


def robot_geometry(measured: dict):
    from .core.geometry import RobotGeometry

    chosen = measured["chosen"]
    pallet = measured["usd"]["pallets"][chosen["pallet"]]["bbox"]["size"][:2]
    return RobotGeometry.from_measured(measured["derived"], pallet)
