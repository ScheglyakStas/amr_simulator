"""One distinct colour per robot (paths, masts, the UI panel): hues spaced by the golden angle, so neighbouring
indices (neighbouring home cells) get clearly different colours for any fleet size."""

from __future__ import annotations

import colorsys


def robot_color(i: int) -> tuple[float, float, float]:
    """RGB in 0..1 for robot index ``i``."""
    h = (0.08 + i * 0.381966) % 1.0
    s = 0.85 if i % 2 == 0 else 0.65
    v = 0.95 if (i // 2) % 2 == 0 else 0.80
    return colorsys.hsv_to_rgb(h, s, v)


def to_u32(rgb, alpha: float = 1.0) -> int:
    """omni.ui colour (0xAABBGGRR)."""
    r, g, b = (int(round(255 * max(0.0, min(1.0, c)))) for c in rgb)
    return (int(round(255 * alpha)) << 24) | (b << 16) | (g << 8) | r
