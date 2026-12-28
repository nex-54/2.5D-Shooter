"""Camera projection, vertical anchors, and distance shading for world sprites."""

from __future__ import annotations

import math
from typing import NamedTuple

from shooter.constants import EYE_HEIGHT, HALF_VIEW_WIDTH, HEIGHT, MAX_DEPTH, WIDTH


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
    max_dist: float = math.inf,
) -> Projection | None:
    """Project a world point onto the view plane, or return None if it is out of range.

    Points beside the screen still project, because a sprite centered there can reach into
    view. DepthBuffer.sprite skips the ones that don't.
    """
    dx = x - camera.x
    dy = y - camera.y
    if not min_dist <= math.hypot(dx, dy) <= max_dist:
        return None
    cos_a, sin_a = math.cos(camera.angle), math.sin(camera.angle)
    depth = dx * cos_a + dy * sin_a
    if depth < 0.1:
        return None
    across = (dy * cos_a - dx * sin_a) / depth
    return Projection(depth, int((across / HALF_VIEW_WIDTH + 1) * WIDTH / 2))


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
