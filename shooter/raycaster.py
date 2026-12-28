"""
Raycasting engine — casts rays from the player's position to build the wall column list.
"""

from __future__ import annotations

import math

from shooter.constants import HALF_VIEW_WIDTH, NUM_RAYS
from shooter.map import (
    BARRIER_TILE,
    DOOR_TILE,
    FLOOR_TILE,
    MAP_H,
    MAP_W,
    LevelState,
    grid_crossings,
)
from shooter.types import BgHit, DoorAnimMap, WallColumn

# Even the longest diagonal reaches a boundary by this depth. All ray endpoints
# lie on one flat plane so a fraction of the ray gives the same fraction of depth.
_FAR_DEPTH = math.hypot(MAP_W, MAP_H)
_PLANE_OFFSETS = tuple((2 * i / NUM_RAYS - 1) * HALF_VIEW_WIDTH for i in range(NUM_RAYS))


def _is_partial(tile: int, coords: tuple[int, int], door_anim: DoorAnimMap) -> bool:
    if tile == BARRIER_TILE:
        return True
    anim = door_anim.get(coords) if tile == DOOR_TILE else None
    return anim is not None and anim["progress"] > 0


def cast_rays(
    world: LevelState, px: float, py: float, pa: float, door_anim: DoorAnimMap | None = None
) -> list[WallColumn]:
    """Cast each column through partial obstacles until it reaches a full wall."""
    if door_anim is None:
        door_anim = {}
    walls: list[WallColumn] = []
    tile_at_cell = world.tile_at_cell
    forward_x = _FAR_DEPTH * math.cos(pa)
    forward_y = _FAR_DEPTH * math.sin(pa)
    for across in _PLANE_OFFSETS:
        dx = forward_x - forward_y * across
        dy = forward_y + forward_x * across
        hits: list[BgHit] = []
        for fraction, col, row, side in grid_crossings(px, py, px + dx, py + dy):
            # Grid traversal already resolved the cell. Read it once for both
            # the solid-tile check and the texture/animation lookup.
            tile = tile_at_cell(col, row)
            if tile == FLOOR_TILE:
                continue
            coords = (col, row)
            depth = max(fraction * _FAR_DEPTH, 0.0001)
            offset = (py + fraction * dy if side == 0 else px + fraction * dx) % 1
            if _is_partial(tile, coords, door_anim):
                hits.append(BgHit(depth, offset, side, tile, coords))
                continue

            # Most columns end at the first hit and need no background records.
            background: tuple[BgHit, ...] = ()
            if hits:
                hits.append(BgHit(depth, offset, side, tile, coords))
                depth, offset, side, tile, coords = hits[0]
                background = tuple(hits[1:])
            walls.append(WallColumn(depth, offset, side, tile, background, coords))
            break
    return walls
