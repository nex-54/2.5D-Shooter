"""Enemy pursuit using a single, lazily built route map per simulation frame."""

from __future__ import annotations

import math
from collections import deque
from functools import cached_property

from shooter.map import LevelState

type Tile = tuple[int, int]


class Navigation:
    def __init__(self, world: LevelState, px: float, py: float) -> None:
        self.world = world
        self.px = px
        self.py = py

    @cached_property
    def _next_tile(self) -> dict[Tile, Tile]:
        """Search outward from the player, pointing each neighbor one step back."""
        goal = math.floor(self.px), math.floor(self.py)
        routes = {goal: goal}
        pending = deque([goal])
        while pending:
            x, y = pending.popleft()
            for tile in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if tile not in routes and not self.world.is_solid(*tile):
                    routes[tile] = (x, y)
                    pending.append(tile)
        return routes

    def advance(self, x: float, y: float, distance: float) -> tuple[float, float]:
        """Pursue directly on clear ground, otherwise aim at an adjacent floor tile."""
        tx, ty = self.px, self.py
        direct = self.world.has_clear_path(x, y, tx, ty)
        if not direct:
            tile = self._next_tile.get((math.floor(x), math.floor(y)))
            if tile is not None:
                tx, ty = tile[0] + 0.5, tile[1] + 0.5

        dx, dy = tx - x, ty - y
        remaining = math.hypot(dx, dy)
        if remaining == 0:
            return x, y
        fraction = min(1.0, distance / remaining)
        nx, ny = x + dx * fraction, y + dy * fraction
        # A closed door can disconnect the maze, or the player can stand on a
        # barrier. Approach in either case without stepping onto the obstacle.
        if not direct and not self.world.has_clear_path(x, y, nx, ny):
            return x, y
        return nx, ny
