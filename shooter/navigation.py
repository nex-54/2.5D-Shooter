"""Enemy pursuit using a single, lazily built route map per simulation frame."""

from __future__ import annotations

import math
from collections import deque
from functools import cached_property

from shooter.constants import ENEMY_SPACING
from shooter.map import LevelState

type Tile = tuple[int, int]
type Neighbor = tuple[float, float, float]  # gap to another enemy, then its position


class Navigation:
    def __init__(self, world: LevelState, px: float, py: float) -> None:
        self.world = world
        self.px = px
        self.py = py
        # Enemies placed so far this frame, which have right of way over later ones.
        self.occupied: list[tuple[float, float]] = []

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

    def advance(
        self, x: float, y: float, distance: float, side: int = 0
    ) -> tuple[float, float, int]:
        """Pursue directly on clear ground, otherwise aim at an adjacent floor tile.

        side is the way this enemy is going around others: 1, -1, or 0 for neither.
        Pass the returned side back in on its next step.
        """
        tx, ty = self.px, self.py
        tile = math.floor(x), math.floor(y)
        next_tile = None
        direct = self.world.has_clear_path(x, y, tx, ty)
        if not direct:
            next_tile = self._next_tile.get(tile)
            if next_tile is not None:
                tx, ty = next_tile[0] + 0.5, next_tile[1] + 0.5

        dx, dy = tx - x, ty - y
        remaining = math.hypot(dx, dy)
        if remaining == 0:
            return x, y, side
        fraction = min(1.0, distance / remaining)
        dx, dy = dx * fraction, dy * fraction
        # A closed door can disconnect the maze, or the player can stand on a
        # barrier. Approach in either case without stepping onto the obstacle.
        if not direct and not self.world.has_clear_path(x, y, x + dx, y + dy):
            return x, y, side

        others = self._others_near(x, y, distance)
        if _keeps_clear(others, x + dx, y + dy):
            return x + dx, y + dy, side if others else 0

        # Follow the outline of the group in the way. Changing sides before getting
        # past it would leave a blocked enemy pacing back and forth.
        stride = math.hypot(dx, dy)
        away = [
            ((x - ox) / gap * stride, (y - oy) / gap * stride) if gap else (dx, dy)
            for gap, ox, oy in others
        ]
        onward = 1 if away[0][0] * dy >= away[0][1] * dx else -1
        for turn in (side,) if side else (onward, -onward):
            for away_x, away_y in away:
                nx, ny = x - away_y * turn, y + away_x * turn
                # Leaving the route or losing sight of the player would undo the progress.
                if direct:
                    on_course = self.world.has_clear_path(nx, ny, tx, ty)
                else:
                    on_course = (math.floor(nx), math.floor(ny)) in (tile, next_tile)
                if (
                    on_course
                    and _keeps_clear(others, nx, ny)
                    and self.world.has_clear_path(x, y, nx, ny)
                ):
                    return nx, ny, turn
        # Half a stride keeps pace behind a slower enemy instead of stopping and starting.
        if _keeps_clear(others, x + dx / 2, y + dy / 2):
            return x + dx / 2, y + dy / 2, side
        return *self.make_room(x, y, distance), side

    def make_room(self, x: float, y: float, distance: float) -> tuple[float, float]:
        """Step away from an enemy standing on nearly the same spot."""
        others = self._others_near(x, y, distance)
        if not others or others[0][0] >= ENEMY_SPACING / 2:
            return x, y
        gap, ox, oy = others[0]
        if gap == 0:
            # No separation vector yet. Try each direction in a deterministic order.
            steps = ((distance, 0.0), (0.0, distance), (-distance, 0.0), (0.0, -distance))
        else:
            away_x, away_y = (x - ox) / gap * distance, (y - oy) / gap * distance
            steps = ((away_x, away_y), (-away_y, away_x), (away_y, -away_x))
        for step_x, step_y in steps:
            nx, ny = x + step_x, y + step_y
            widens = all(math.hypot(nx - ox, ny - oy) > gap for _, ox, oy in others)
            if widens and self.world.has_clear_path(x, y, nx, ny):
                return nx, ny
        return x, y

    def _others_near(self, x: float, y: float, distance: float) -> list[Neighbor]:
        """Enemies a step of this length could crowd, nearest first."""
        gaps = ((math.hypot(x - ox, y - oy), ox, oy) for ox, oy in self.occupied)
        return sorted(other for other in gaps if other[0] < ENEMY_SPACING + distance)


def _keeps_clear(others: list[Neighbor], nx: float, ny: float) -> bool:
    """Whether a spot has room, or at least more of it than an enemy already too close."""
    return all(math.hypot(nx - ox, ny - oy) >= min(ENEMY_SPACING, gap) for gap, ox, oy in others)
