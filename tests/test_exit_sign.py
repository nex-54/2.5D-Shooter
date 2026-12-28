"""The exit sign respects walls and, like the prompt at the door, shows the lock."""

from __future__ import annotations

import math

import numpy as np
import pygame
import pygame.freetype
import pytest

from shooter.constants import HEIGHT, WIDTH, YELLOW
from shooter.entities import Boss
from shooter.map import BARRIER_TILE, EXIT_TILE, WALL_TILE
from shooter.occlusion import DepthBuffer
from shooter.raycaster import cast_rays
from shooter.render_game import draw_frame
from shooter.state import GameState
from shooter.textures import generate_textures

LOCKED_COLOR = (110, 20, 20)
OPEN_COLOR = (20, 80, 20)


@pytest.fixture
def state(state: GameState) -> GameState:
    """Stand in a hall, facing an exit six tiles away. The boss is alive, out of sight."""
    state.world.maze[5][19] = EXIT_TILE
    state.world.exit_pos = (19, 5)
    state.px, state.py = 12.5, 5.5
    state.boss = Boss(2.5, 15.5)
    return state


def columns_with(
    color: tuple[int, int, int],
    state: GameState,
    screen: pygame.Surface,
    font: pygame.freetype.Font,
    depth: DepthBuffer,
) -> list[int]:
    """Draw a frame and return the screen columns that contain an exact color."""
    draw_frame(state, screen, font, generate_textures(), depth, False)
    matches = (pygame.surfarray.array3d(screen) == color).all(axis=2)
    return np.flatnonzero(matches.any(axis=1)).tolist()


@pytest.mark.parametrize(
    "tile, visible", ((BARRIER_TILE, True), (WALL_TILE, False)), ids=("barrier", "wall")
)
def test_only_full_walls_hide_the_sign(
    tile: int,
    visible: bool,
    state: GameState,
    screen: pygame.Surface,
    font: pygame.freetype.Font,
    depth: DepthBuffer,
) -> None:
    state.world.maze[5][15] = tile
    assert bool(columns_with(LOCKED_COLOR, state, screen, font, depth)) is visible


def test_a_nearer_corner_covers_part_of_the_sign(
    state: GameState, screen: pygame.Surface, font: pygame.freetype.Font, depth: DepthBuffer
) -> None:
    # The corner at (15, 5) lies just left of the line to the middle of the exit.
    state.world.maze[4][15] = WALL_TILE
    state.py = 4.7
    state.pa = math.atan2(5.5 - state.py, 19 - state.px)
    walls = cast_rays(state.world, state.px, state.py, state.pa)
    columns = columns_with(LOCKED_COLOR, state, screen, font, depth)
    assert columns
    assert all(walls[column].tile_coords != (15, 4) for column in columns)


def test_the_sign_turns_from_red_to_green_when_the_boss_dies(
    state: GameState, screen: pygame.Surface, font: pygame.freetype.Font, depth: DepthBuffer
) -> None:
    assert columns_with(LOCKED_COLOR, state, screen, font, depth)
    assert not columns_with(OPEN_COLOR, state, screen, font, depth)
    assert state.boss is not None
    state.boss.alive = False
    assert columns_with(OPEN_COLOR, state, screen, font, depth)
    assert not columns_with(LOCKED_COLOR, state, screen, font, depth)


@pytest.mark.parametrize(
    "x, angle, boss_alive, prompted",
    (
        (17.5, 0.0, True, True),
        (17.5, 0.0, False, False),
        (17.5, math.pi, True, False),
        (15.5, 0.0, True, False),
    ),
    ids=("locked", "open", "facing-away", "too-far"),
)
def test_a_prompt_explains_the_lock_at_the_door(
    x: float,
    angle: float,
    boss_alive: bool,
    prompted: bool,
    state: GameState,
    screen: pygame.Surface,
    font: pygame.freetype.Font,
    depth: DepthBuffer,
) -> None:
    state.px, state.pa = x, angle
    assert state.boss is not None
    state.boss.alive = boss_alive
    assert state.faces_locked_exit() is prompted

    draw_frame(state, screen, font, generate_textures(), depth, False)
    prompt_area = screen.subsurface((WIDTH // 4, HEIGHT // 2 + 55, WIDTH // 2, 30))
    text = (pygame.surfarray.array3d(prompt_area) == YELLOW).all(axis=2)
    assert bool(text.any()) is prompted
