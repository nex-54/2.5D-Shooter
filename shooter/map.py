"""
Maze layout, tile constants, and spatial query helpers.

Each GameState owns a LevelState. Generation returns a fresh map, and spatial
queries operate only on that instance.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

FLOOR_TILE = 0
WALL_TILE = 1
EXIT_TILE = 2
BARRIER_TILE = 4
DOOR_TILE = 5

BARRIER_HEIGHT = 1 / 3  # in wall heights
BARRIER_CLEARANCE = 0.3  # jump height that carries the player onto a barrier

MAP_W = 20
MAP_H = 20

# The player starts here. The maze is carved from it, so it must be an odd cell.
START_TILE: tuple[int, int] = (1, 1)


def start_distance(col: int, row: int) -> int:
    """Manhattan distance in tiles from the player's start."""
    return abs(col - START_TILE[0]) + abs(row - START_TILE[1])


def grid_crossings(
    x1: float, y1: float, x2: float, y2: float
) -> Iterator[tuple[float, int, int, int]]:
    """Yield (fraction, col, row, side) for each tile entered after the starting tile.

    Side 0 crosses a vertical edge, 1 a horizontal edge. At a corner, visit both
    touching neighbors before the diagonal tile so even a grazing ray hits a wall.
    """
    col, row = math.floor(x1), math.floor(y1)
    end_x, end_y = math.floor(x2), math.floor(y2)
    dx, dy = x2 - x1, y2 - y1
    step_x = 1 if dx > 0 else -1
    step_y = 1 if dy > 0 else -1
    # At each edge, the following parallel edge is always one tile farther away.
    stride_x = abs(1 / dx) if col != end_x else math.inf
    stride_y = abs(1 / dy) if row != end_y else math.inf
    next_x = (col + (1 if dx > 0 else 0) - x1) / dx if col != end_x else math.inf
    next_y = (row + (1 if dy > 0 else 0) - y1) / dy if row != end_y else math.inf
    while col != end_x or row != end_y:
        if abs(next_x - next_y) <= 1e-12:
            fraction = min(next_x, next_y)
            yield fraction, col + step_x, row, 0
            yield fraction, col, row + step_y, 1
            col += step_x
            row += step_y
            yield fraction, col, row, 1
            next_x = next_x + stride_x if col != end_x else math.inf
            next_y = next_y + stride_y if row != end_y else math.inf
        elif next_x < next_y:
            col += step_x
            yield next_x, col, row, 0
            next_x = next_x + stride_x if col != end_x else math.inf
        else:
            row += step_y
            yield next_y, col, row, 1
            next_y = next_y + stride_y if row != end_y else math.inf


@dataclass
class LevelState:
    """One game's map and spawn locations; never shared between game sessions."""

    maze: list[list[int]] = field(
        default_factory=lambda: [[WALL_TILE] * MAP_W for _ in range(MAP_H)]
    )
    door_positions: list[tuple[int, int]] = field(default_factory=list[tuple[int, int]])
    exit_pos: tuple[int, int] = (MAP_W - 2, MAP_H - 1)
    player_spawn: tuple[float, float] = (START_TILE[0] + 0.5, START_TILE[1] + 0.5)
    boss_spawn: tuple[float, float] = (MAP_W - 4.5, MAP_H - 2.5)

    def tile_at(self, x: float, y: float) -> int:
        """Return the tile value at world position (x, y)."""
        return self.tile_at_cell(math.floor(x), math.floor(y))

    def tile_at_cell(self, col: int, row: int) -> int:
        """Look up an already resolved grid cell, treating the exterior as wall."""
        if 0 <= col < MAP_W and 0 <= row < MAP_H:
            return self.maze[row][col]
        return WALL_TILE

    def is_blocked(self, x: float, y: float, jump_h: float, exit_open: bool = False) -> bool:
        """Check if position is blocked considering jump height.

        The exit is a closed door until exit_open is set (the level boss is dead)."""
        t = self.tile_at(x, y)
        if t == WALL_TILE or t == DOOR_TILE:
            return True
        if t == EXIT_TILE and not exit_open:
            return True
        if t == BARRIER_TILE and jump_h < BARRIER_CLEARANCE:
            return True
        return False

    def is_solid(self, x: float, y: float) -> bool:
        """Check if a tile blocks enemies and door targeting (walls, exit, barrier, and door tiles).
        Even an unlocked exit looks like a closed door, so an enemy inside would be invisible.
        raycaster.cast_rays applies the same rule to the tiles it reads."""
        return self.tile_at(x, y) != FLOOR_TILE

    def blocks_sight(self, x: float, y: float) -> bool:
        """Check if a tile blocks sight and projectiles (walls, doors, and the exit).
        Barriers sit below eye level, so shots, rockets, and enemies see over them."""
        t = self.tile_at(x, y)
        return t in (WALL_TILE, DOOR_TILE, EXIT_TILE)

    def wall_hit_fraction(self, x1: float, y1: float, x2: float, y2: float) -> float | None:
        """Return the fraction along a segment where it first touches an opaque tile.

        At grid corners, check both neighboring tiles so sight cannot pass through
        a diagonal wall seam. Barriers remain transparent at eye level.
        """
        hit = self._first_tile_hit(x1, y1, x2, y2, self.blocks_sight)
        return None if hit is None else hit[0]

    def _first_tile_hit(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        blocks: Callable[[float, float], bool],
    ) -> tuple[float, tuple[int, int]] | None:
        """Return the first blocking tile and contact fraction along a grid segment."""
        cx, cy = math.floor(x1), math.floor(y1)
        if blocks(cx, cy):
            return 0.0, (cx, cy)

        for fraction, col, row, _ in grid_crossings(x1, y1, x2, y2):
            if blocks(col, row):
                return max(0.0, min(1.0, fraction)), (col, row)
        return None

    def has_line_of_sight(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Whether the entire segment is clear, including corner contacts."""
        return self.wall_hit_fraction(x1, y1, x2, y2) is None

    def has_clear_path(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Test enemy movement along a segment. Barriers and exits block the path."""
        return self._first_tile_hit(x1, y1, x2, y2, self.is_solid) is None

    def find_door_in_front(
        self, px: float, py: float, pa: float, max_range: float = 2.5
    ) -> tuple[int, int] | None:
        """Find a door if it is the first solid tile along the interaction ray."""
        tile = self.tile_in_front(px, py, pa, max_range)
        if tile is not None and self.tile_at(*tile) == DOOR_TILE:
            return tile
        return None

    def tile_in_front(
        self, px: float, py: float, pa: float, max_range: float = 2.5
    ) -> tuple[int, int] | None:
        """Find the first solid tile along the interaction ray."""
        if max_range <= 0:
            return None
        hit = self._first_tile_hit(
            px,
            py,
            px + math.cos(pa) * max_range,
            py + math.sin(pa) * max_range,
            self.is_solid,
        )
        return None if hit is None else hit[1]


def _carve_maze(rng: random.Random, grid: list[list[int]]) -> None:
    """Recursive backtracker on odd cells. grid must start as all walls."""
    stack = [START_TILE]
    start_c, start_r = START_TILE
    grid[start_r][start_c] = FLOOR_TILE
    visited = {START_TILE}
    while stack:
        c, r = stack[-1]
        neighbours: list[tuple[int, int, int, int]] = []
        for dc, dr in ((2, 0), (-2, 0), (0, 2), (0, -2)):
            nc, nr = c + dc, r + dr
            if 1 <= nc < MAP_W - 1 and 1 <= nr < MAP_H - 1 and (nc, nr) not in visited:
                neighbours.append((nc, nr, dc, dr))
        if not neighbours:
            stack.pop()
            continue
        nc, nr, dc, dr = rng.choice(neighbours)
        grid[r + dr // 2][c + dc // 2] = FLOOR_TILE
        grid[nr][nc] = FLOOR_TILE
        visited.add((nc, nr))
        stack.append((nc, nr))


def _open_extra_walls(rng: random.Random, grid: list[list[int]], count: int) -> None:
    """Randomly remove interior walls to add loops/rooms."""
    candidates: list[tuple[int, int]] = []
    for r in range(1, MAP_H - 1):
        for c in range(1, MAP_W - 1):
            if grid[r][c] != WALL_TILE:
                continue
            # Needs at least two opposing open neighbours so removal creates a loop/passage.
            horiz = grid[r][c - 1] == FLOOR_TILE and grid[r][c + 1] == FLOOR_TILE
            vert = grid[r - 1][c] == FLOOR_TILE and grid[r + 1][c] == FLOOR_TILE
            if horiz or vert:
                candidates.append((c, r))
    rng.shuffle(candidates)
    for c, r in candidates[:count]:
        grid[r][c] = FLOOR_TILE


def _place_exit(rng: random.Random, grid: list[list[int]]) -> tuple[int, int]:
    """Carve an exit on the far edge from the player start. Returns (ex, ey).

    DFS only visits odd-indexed cells, so even rows/cols are walls. We pick an
    odd-indexed floor tile in the bottom-right quadrant and knock out a straight
    corridor from it to the nearest boundary, placing the EXIT_TILE there.
    """
    anchors: list[tuple[int, int]] = []
    for r in range(MAP_H // 2 | 1, MAP_H - 1, 2):
        for c in range(MAP_W // 2 | 1, MAP_W - 1, 2):
            if grid[r][c] == FLOOR_TILE:
                anchors.append((c, r))
    if not anchors:
        # Degenerate fallback: use (MAP_W-3, MAP_H-3) — an odd cell that DFS visits.
        ac, ar = MAP_W - 3, MAP_H - 3
        grid[ar][ac] = FLOOR_TILE
        anchors.append((ac, ar))
    ac, ar = rng.choice(anchors)

    if rng.random() < 0.5:
        for r in range(ar + 1, MAP_H - 1):
            grid[r][ac] = FLOOR_TILE
        ex, ey = ac, MAP_H - 1
    else:
        for c in range(ac + 1, MAP_W - 1):
            grid[ar][c] = FLOOR_TILE
        ex, ey = MAP_W - 1, ar
    grid[ey][ex] = EXIT_TILE
    return ex, ey


def _pick_boss_tile(rng: random.Random, grid: list[list[int]], ex: int, ey: int) -> tuple[int, int]:
    """Pick a floor tile within ~3 tiles of the exit for the boss spawn."""
    candidates: list[tuple[int, int]] = []
    for r in range(max(1, ey - 3), min(MAP_H - 1, ey + 4)):
        for c in range(max(1, ex - 3), min(MAP_W - 1, ex + 4)):
            if grid[r][c] == FLOOR_TILE and start_distance(c, r) > 5:
                candidates.append((c, r))
    if not candidates:
        for r in range(MAP_H // 2, MAP_H - 1):
            for c in range(MAP_W // 2, MAP_W - 1):
                if grid[r][c] == FLOOR_TILE:
                    candidates.append((c, r))
    return rng.choice(candidates)


def _place_doors(rng: random.Random, grid: list[list[int]], count: int) -> list[tuple[int, int]]:
    """Place doors on corridor chokepoints. Returns list of (col, row)."""
    candidates: list[tuple[int, int]] = []
    for r in range(1, MAP_H - 1):
        for c in range(1, MAP_W - 1):
            if grid[r][c] != FLOOR_TILE:
                continue
            if (c, r) == START_TILE:
                continue
            left = grid[r][c - 1]
            right = grid[r][c + 1]
            up = grid[r - 1][c]
            down = grid[r + 1][c]
            horizontal = up == down == WALL_TILE and left == right == FLOOR_TILE
            vertical = left == right == WALL_TILE and up == down == FLOOR_TILE
            if horizontal or vertical:
                candidates.append((c, r))
    rng.shuffle(candidates)
    placed: list[tuple[int, int]] = []
    for c, r in candidates:
        if len(placed) >= count:
            break
        if any(abs(c - pc) + abs(r - pr) < 3 for pc, pr in placed):
            continue
        grid[r][c] = DOOR_TILE
        placed.append((c, r))
    return placed


def _place_barriers(
    rng: random.Random, grid: list[list[int]], count: int, ex: int, ey: int
) -> None:
    """Place low barriers on random floor tiles, away from start and exit."""
    candidates: list[tuple[int, int]] = []
    for r in range(2, MAP_H - 2):
        for c in range(2, MAP_W - 2):
            if grid[r][c] != FLOOR_TILE:
                continue
            if start_distance(c, r) < 4:
                continue
            if abs(c - ex) + abs(r - ey) < 3:
                continue
            candidates.append((c, r))
    rng.shuffle(candidates)
    # Filter after shuffling so unaffected seeds keep their layout and spawns.
    for c, r in candidates:
        if count == 0:
            break
        # A barrier blocks door targeting even when the player is standing on it.
        if DOOR_TILE in (grid[r][c - 1], grid[r][c + 1], grid[r - 1][c], grid[r + 1][c]):
            continue
        grid[r][c] = BARRIER_TILE
        count -= 1


def generate_level(level: int, rng: random.Random) -> LevelState:
    """Build a fresh level using a caller-owned source of randomness."""
    grid = [[WALL_TILE] * MAP_W for _ in range(MAP_H)]
    _carve_maze(rng, grid)
    _open_extra_walls(rng, grid, 20 + min(level, 5))

    ex, ey = _place_exit(rng, grid)
    doors = _place_doors(rng, grid, rng.randint(3, 5))
    _place_barriers(rng, grid, rng.randint(1, 3), ex, ey)
    # Pick the boss tile last so a door or barrier can't land on it and trap
    # the boss inside a solid tile (the exit only unlocks once the boss dies).
    bx, by = _pick_boss_tile(rng, grid, ex, ey)

    return LevelState(
        maze=grid, door_positions=doors, exit_pos=(ex, ey), boss_spawn=(bx + 0.5, by + 0.5)
    )
