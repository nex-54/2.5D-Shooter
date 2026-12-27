"""Camera projection, vertical anchors, and distance shading for world sprites."""

from __future__ import annotations

import math
from typing import NamedTuple

from shooter.constants import EYE_HEIGHT, FOV, HALF_FOV, HEIGHT, MAX_DEPTH, WIDTH, normalize_angle


class Camera(NamedTuple):
    """The viewpoint every sprite is projected from."""

    x: float
    y: float
    angle: float
    eye_height: float = EYE_HEIGHT


class Projection(NamedTuple):
    depth: float  # camera depth, the same measure as the wall depth buffer
    screen_x: int


def project(
    camera: Camera,
    x: float,
    y: float,
    *,
    min_dist: float,
    fov_margin: float,
    max_dist: float = math.inf,
) -> Projection | None:
    """Project a world point onto the screen, or return None if it can't be seen.

    fov_margin widens the view cone for sprites that extend past their center.
    """
    dx = x - camera.x
    dy = y - camera.y
    dist = math.hypot(dx, dy)
    if dist < min_dist or dist > max_dist:
        return None
    diff = normalize_angle(math.atan2(dy, dx) - camera.angle)
    if abs(diff) > HALF_FOV + fov_margin:
        return None
    depth = dist * math.cos(diff)
    if depth < 0.1:
        return None
    return Projection(depth, int((diff / FOV + 0.5) * WIDTH))


def eye_row(depth: float, eye_height: float) -> int:
    """Screen row of standing eye height, where floating sprites are anchored, at a depth.

    Raising the eye lowers nearby objects more than distant ones."""
    return HEIGHT // 2 + int((eye_height - EYE_HEIGHT) * HEIGHT / depth)


def floor_row(depth: float, eye_height: float) -> int:
    """Screen row where the floor meets a sprite standing at a depth."""
    return HEIGHT // 2 + int(eye_height * HEIGHT / depth)


def depth_shade(depth: float, darkest: float) -> float:
    return max(darkest, min(1.0, 1.0 - (depth - 1) / MAX_DEPTH))


def shade_color(
    color: tuple[int, int, int], shade: float, boost: float = 1.0
) -> tuple[int, int, int]:
    return (
        min(255, max(0, int(color[0] * shade * boost))),
        min(255, max(0, int(color[1] * shade * boost))),
        min(255, max(0, int(color[2] * shade * boost))),
    )
