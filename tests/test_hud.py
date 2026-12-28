"""The crosshair, HUD, minimap, prompts, and overlays must show the current game state."""

from __future__ import annotations

import math
from collections.abc import Callable
from unittest.mock import patch

import numpy as np
import pygame
import pygame.freetype
import pytest

from shooter.constants import (
    GREEN,
    HEIGHT,
    LEVEL_BANNER_DURATION,
    MINIMAP_MARGIN,
    MINIMAP_SCALE,
    PLAYER_MAX_HP,
    RED,
    WHITE,
    WIDTH,
    YELLOW,
    Weapon,
)
from shooter.entities import Boss, Enemy, HealthPack, Rocket, Scout, Spider, WeaponPickup
from shooter.map import BARRIER_TILE, DOOR_TILE, MAP_W, START_TILE, WALL_TILE
from shooter.occlusion import DepthBuffer
from shooter.render_game import draw_frame, draw_game_over, draw_level_banner
from shooter.simulation import open_door
from shooter.state import GameState
from shooter.textures import generate_textures
from shooter.types import Sfx
from tests.support import exploding_rocket, make_screen, shows_prompt

type Pixels = np.typing.NDArray[np.uint8]
type DrawFrame = Callable[[], Pixels]
type MapEntity = Enemy | HealthPack | WeaponPickup | Rocket


@pytest.fixture
def state(state: GameState) -> GameState:
    state.px, state.py = 5.5, 5.5
    return state


@pytest.fixture
def frame(
    state: GameState, screen: pygame.Surface, font: pygame.freetype.Font, depth: DepthBuffer
) -> DrawFrame:
    """Draw complete frames, so tests also cover how game state reaches each element."""
    textures = generate_textures()

    def draw() -> Pixels:
        draw_frame(state, screen, font, textures, depth, False)
        return pygame.surfarray.array3d(screen)

    return draw


def map_point(x: float, y: float) -> tuple[int, int]:
    """Screen position of a world position on the minimap."""
    left = WIDTH - MINIMAP_MARGIN - MAP_W * MINIMAP_SCALE
    return int(left + x * MINIMAP_SCALE), int(MINIMAP_MARGIN + y * MINIMAP_SCALE)


def shotgun_pickup(x: float, y: float) -> WeaponPickup:
    return WeaponPickup(x, y, Weapon.SHOTGUN)


def flying_rocket(x: float, y: float) -> Rocket:
    return Rocket(x, y, 0.0)


def test_the_crosshair_marks_the_center_of_the_view(frame: DrawFrame) -> None:
    left, top = WIDTH // 2 - 30, HEIGHT // 2 - 30
    middle = frame()[left : left + 60, top : top + 60]
    xs, ys = np.nonzero((middle == WHITE).all(axis=2))
    assert xs.mean() == pytest.approx(30, abs=1)
    assert ys.mean() == pytest.approx(30, abs=1)
    assert np.ptp(xs) == np.ptp(ys) > 10


@pytest.mark.parametrize(
    "name, value",
    (
        ("hp", 57),
        ("ammo", [1, 1, 2, 1]),
        ("kills", 1),
        ("total_enemies", 20),
        ("level", 2),
        ("weapon", Weapon.SHOTGUN),
        ("god_mode", True),
    ),
)
def test_every_hud_value_is_visible(
    name: str, value: object, state: GameState, frame: DrawFrame
) -> None:
    # Rockets use an ammo pool with a different index than the weapon itself.
    state.weapon, state.ammo = Weapon.ROCKETS, [1, 1, 1, 1]
    # The weapon in the player's hands must not stand in for its name.
    with patch("shooter.render_game.draw_weapon"):
        before = frame()
        setattr(state, name, value)
        after = frame()
    changed = (before != after).any(axis=(0, 2))
    assert changed[HEIGHT - 60 :].any()
    assert not changed[: HEIGHT - 60].any()


def test_the_health_bar_shrinks_and_turns_red_when_low(state: GameState, frame: DrawFrame) -> None:
    def bar(hp: int, color: tuple[int, int, int]) -> int:
        state.hp = hp
        # This row of the bar runs below its label.
        return int((frame()[:, HEIGHT - 30] == color).all(axis=1).sum())

    full = bar(PLAYER_MAX_HP, GREEN)
    assert full > 0
    assert bar(41, GREEN) == pytest.approx(full * 0.41, abs=1)
    assert bar(40, RED) == pytest.approx(full * 0.40, abs=1)
    assert bar(40, GREEN) == 0


def test_minimap_tiles_have_distinct_colors(state: GameState, frame: DrawFrame) -> None:
    state.pa = math.pi  # keep the added tiles out of the view, behind the player
    added = ((10, 10), (11, 10), (12, 10))
    floor = frame()
    state.world.maze[10][10:13] = [WALL_TILE, BARRIER_TILE, DOOR_TILE]
    pixels = frame()
    # The map's floor is translucent, so compare each tile with the floor at the same spot.
    for col, row in added:
        point = map_point(col + 0.5, row + 0.5)
        assert (pixels[point] != floor[point]).any()
    tiles = (*added, START_TILE, state.world.exit_pos)
    colors = {tuple(pixels[map_point(col + 0.5, row + 0.5)].tolist()) for col, row in tiles}
    assert len(colors) == len(tiles)


@pytest.mark.parametrize(
    "create",
    (
        Enemy,
        Scout,
        Spider,
        Boss,
        HealthPack,
        shotgun_pickup,
        flying_rocket,
        exploding_rocket,
    ),
    ids=("enemy", "scout", "spider", "boss", "health", "weapon", "rocket", "explosion"),
)
def test_the_minimap_marks_entities_until_they_are_gone(
    create: Callable[[float, float], MapEntity], state: GameState, frame: DrawFrame
) -> None:
    state.pa = math.pi
    empty = frame()
    entity = create(12.5, 5.5)  # behind the player, so only its marker can show
    if isinstance(entity, Enemy):
        state.enemies = [entity]
    elif isinstance(entity, HealthPack):
        state.health_packs = [entity]
    elif isinstance(entity, WeaponPickup):
        state.weapon_pickups = [entity]
    else:
        state.rockets = [entity]

    xs, ys = np.nonzero((frame() != empty).any(axis=2))
    x, y = map_point(12.5, 5.5)
    assert xs.size > 0
    assert np.hypot(xs - x, ys - y).max() < 1.5 * MINIMAP_SCALE

    if isinstance(entity, HealthPack | WeaponPickup):
        entity.active = False
    else:
        entity.alive = False
    np.testing.assert_array_equal(frame(), empty)


@pytest.mark.parametrize(
    "angle, dx, dy",
    ((0.0, 1, 0), (math.pi / 2, 0, 1), (math.pi, -1, 0), (3 * math.pi / 2, 0, -1)),
    ids=("east", "south", "west", "north"),
)
def test_the_minimap_arrow_points_where_the_player_looks(
    angle: float, dx: int, dy: int, state: GameState, frame: DrawFrame
) -> None:
    state.pa = angle
    pixels = frame()
    x, y = map_point(state.px, state.py)
    assert tuple(pixels[x + 6 * dx, y + 6 * dy]) == GREEN
    assert tuple(pixels[x - 6 * dx, y - 6 * dy]) != GREEN


def test_a_prompt_offers_to_open_a_door_until_it_moves(
    state: GameState, screen: pygame.Surface, frame: DrawFrame, sfx: Sfx
) -> None:
    frame()
    assert not shows_prompt(screen)
    state.world.maze[5][7] = DOOR_TILE
    frame()
    assert shows_prompt(screen)
    open_door(state, sfx)
    frame()
    assert not shows_prompt(screen)


def test_the_level_banner_names_the_level_and_fades_away(
    state: GameState, font: pygame.freetype.Font
) -> None:
    def banner(level: int, timer: int) -> Pixels:
        state.level, state.level_banner_timer = level, timer
        screen = make_screen()
        draw_level_banner(screen, state, font)
        return pygame.surfarray.array3d(screen)

    blank = pygame.surfarray.array3d(make_screen())
    fresh = banner(1, LEVEL_BANNER_DURATION)
    fading = banner(1, LEVEL_BANNER_DURATION // 4)
    assert (fresh == YELLOW).all(axis=2).any()
    assert fresh.max() > fading.max() > blank.max()
    assert (banner(2, LEVEL_BANNER_DURATION) != fresh).any()
    # A long frame can leave the timer below zero.
    for timer in (0, -16):
        np.testing.assert_array_equal(banner(1, timer), blank)


@pytest.mark.parametrize("name, value", (("level", 2), ("kills", 1), ("total_enemies", 20)))
def test_the_game_over_screen_reports_the_result(
    name: str, value: int, state: GameState, font: pygame.freetype.Font
) -> None:
    def report() -> Pixels:
        screen = make_screen()
        draw_game_over(screen, state, font, font)
        return pygame.surfarray.array3d(screen)

    before = report()
    assert (before == RED).all(axis=2).any()
    setattr(state, name, value)
    assert (report() != before).any()
