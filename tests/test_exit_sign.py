"""The exit sign hangs in the world, so walls hide it and low barriers don't."""

from __future__ import annotations

import math

import numpy as np
import pygame
import pygame.freetype
import pytest

from shooter.map import BARRIER_TILE, EXIT_TILE, WALL_TILE
from shooter.occlusion import DepthBuffer
from shooter.raycaster import cast_rays
from shooter.render_game import draw_frame
from shooter.state import GameState
from shooter.textures import generate_textures

SIGN_COLOR = (20, 80, 20)


@pytest.fixture
def state(state: GameState) -> GameState:
    """Stand in a hall, facing an exit six tiles away."""
    state.world.maze[5][19] = EXIT_TILE
    state.world.exit_pos = (19, 5)
    state.px, state.py = 12.5, 5.5
    return state


def sign_columns(
    state: GameState, screen: pygame.Surface, font: pygame.freetype.Font, depth: DepthBuffer
) -> list[int]:
    """Draw a frame and return the screen columns that show the sign's background."""
    draw_frame(state, screen, font, generate_textures(), depth, False)
    sign = (pygame.surfarray.array3d(screen) == SIGN_COLOR).all(axis=2)
    return np.flatnonzero(sign.any(axis=1)).tolist()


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
    assert bool(sign_columns(state, screen, font, depth)) is visible


def test_a_nearer_corner_covers_part_of_the_sign(
    state: GameState, screen: pygame.Surface, font: pygame.freetype.Font, depth: DepthBuffer
) -> None:
    # The corner at (15, 5) lies just left of the line to the middle of the exit.
    state.world.maze[4][15] = WALL_TILE
    state.py = 4.7
    state.pa = math.atan2(5.5 - state.py, 19 - state.px)
    walls = cast_rays(state.world, state.px, state.py, state.pa)
    columns = sign_columns(state, screen, font, depth)
    assert columns
    assert all(walls[column].tile_coords != (15, 4) for column in columns)
