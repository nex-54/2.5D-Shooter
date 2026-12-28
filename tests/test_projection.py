"""Walls, floors, and sprites must share one flat view plane across the whole screen."""

from __future__ import annotations

import math

import numpy as np
import pygame
import pytest

from shooter.constants import HEIGHT, TEX_SIZE, WIDTH
from shooter.map import BARRIER_TILE, MAP_H, WALL_TILE, LevelState
from shooter.occlusion import DepthBuffer
from shooter.raycaster import cast_rays
from shooter.render_projection import Camera, project
from shooter.render_sprites import draw_rocket, draw_weapon_pickup
from shooter.render_world import draw_floor_ceiling
from shooter.types import Textures
from tests.support import foreground_sprites


def south_wall_base(world: LevelState, camera: Camera) -> list[tuple[int, float]]:
    """Screen columns that hit the map's south wall, and the row where it meets the floor."""
    walls = cast_rays(world, camera.x, camera.y, camera.angle)
    return [
        (column, HEIGHT / 2 + camera.eye_height * HEIGHT / wall.depth)
        for column, wall in enumerate(walls)
        if wall.tile_coords[1] == MAP_H - 1
    ]


def test_walls_seen_at_an_angle_keep_straight_edges(world: LevelState) -> None:
    base = south_wall_base(world, Camera(10.5, 17.0, math.radians(12)))
    assert len(base) > WIDTH // 3
    (left, left_row), (right, right_row) = base[0], base[-1]
    slope = (right_row - left_row) / (right - left)
    assert max(abs(row - left_row - slope * (column - left)) for column, row in base) < 0.5


@pytest.mark.parametrize(
    "dx, dy", ((1, 1), (1, -1), (-1, 1), (-1, -1)), ids=("se", "ne", "sw", "nw")
)
@pytest.mark.parametrize("side", (0, 1), ids=("vertical", "horizontal"))
def test_rendered_corner_matches_sight_and_targeting(
    world: LevelState, dx: int, dy: int, side: int
) -> None:
    col, row = (5 + dx, 5) if side == 0 else (5, 5 + dy)
    world.maze[row][col] = WALL_TILE
    angle = math.atan2(dy, dx)
    assert not world.has_line_of_sight(5.5, 5.5, 5.5 + dx, 5.5 + dy)
    walls = cast_rays(world, 5.5, 5.5, angle)
    center = walls[WIDTH // 2]
    assert center.tile_coords == world.tile_in_front(5.5, 5.5, angle) == (col, row)
    assert center.side == side
    assert center.depth == pytest.approx(math.sqrt(0.5))
    # Just one of the adjacent rays should miss this corner.
    assert sum(walls[WIDTH // 2 + i].tile_coords == (col, row) for i in (-1, 1)) == 1


def test_barrier_at_corner_does_not_hide_a_wall_touching_the_same_corner(world: LevelState) -> None:
    world.maze[5][6] = BARRIER_TILE
    world.maze[6][5] = WALL_TILE
    center = cast_rays(world, 5.5, 5.5, math.pi / 4)[WIDTH // 2]
    assert center.tile_coords == (6, 5)
    assert len(center.bg_hits) == 1
    assert center.bg_hits[0].tile_coords == (5, 6)
    assert center.bg_hits[0].depth == center.depth


def test_the_floor_meets_walls_at_their_base(world: LevelState, screen: pygame.Surface) -> None:
    # Light the half of each floor tile that lies just past a grid line, such as the wall's.
    floor = np.zeros((TEX_SIZE, TEX_SIZE, 3), np.float32)
    floor[:, : TEX_SIZE // 2] = 255
    dark = np.zeros_like(floor)
    camera = Camera(10.5, 17.0, math.radians(12))
    textures = Textures(samples={"floor": floor, "ceil": dark, "door": dark})
    draw_floor_ceiling(world, screen, camera.x, camera.y, camera.angle, textures)
    lit = pygame.surfarray.array3d(screen).any(axis=2)
    for column, row in south_wall_base(world, camera):
        if row < HEIGHT - 2:
            assert lit[column, round(row) - 2], column
            assert not lit[column, round(row) + 2], column


@pytest.mark.parametrize("angle", (-0.55, -0.3, 0.0, 0.3, 0.55))
def test_sprites_line_up_with_walls_across_the_screen(angle: float, world: LevelState) -> None:
    world.maze[5][8] = WALL_TILE
    camera = Camera(2.5, 5.5, angle)
    hits = [
        column
        for column, wall in enumerate(cast_rays(world, camera.x, camera.y, camera.angle))
        if wall.tile_coords == (8, 5)
    ]
    for corner, column in (((8, 5), hits[0]), ((8, 6), hits[-1])):
        view = project(camera, *corner, min_dist=0.1)
        assert view is not None
        if 0 < column < WIDTH - 1:  # otherwise the corner is off screen
            assert abs(view.screen_x - column) <= 1


@pytest.mark.parametrize("kind, distance", (("weapon", 1.5), ("explosion", 2.0)))
def test_sprites_slide_off_the_screen_instead_of_vanishing(
    kind: str, distance: float, screen: pygame.Surface, depth: DepthBuffer
) -> None:
    sprites = foreground_sprites(distance, 0.0)
    widths: list[int] = []
    for step in range(180):
        screen.fill((0, 0, 0))
        camera = Camera(0.0, 0.0, -math.radians(step / 2))
        if kind == "weapon":
            draw_weapon_pickup(screen, sprites.weapon, camera, depth)
        else:
            draw_rocket(screen, sprites.explosion, camera, depth)
        widths.append(int(pygame.surfarray.array2d(screen).any(axis=1).sum()))
    assert widths[0] > 0
    assert widths[-1] == 0
    # Each half degree may uncover a sliver, never a large piece at once.
    assert max(a - b for a, b in zip(widths, widths[1:], strict=False)) < WIDTH // 25
