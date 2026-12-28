"""Headless rendering checks for texture sampling and cache invalidation."""

from __future__ import annotations

import math

import numpy as np
import pygame
import pytest

from shooter.constants import EYE_HEIGHT, HEIGHT, TEX_SIZE, WIDTH
from shooter.map import BARRIER_TILE, DOOR_TILE, FLOOR_TILE, LevelState
from shooter.occlusion import DepthBuffer
from shooter.raycaster import cast_rays
from shooter.render_world import draw_3d, draw_floor_ceiling
from shooter.state import GameState, start_level
from shooter.types import DoorAnim, DoorAnimMap, Textures
from tests.support import BACKGROUND, wall_textures


@pytest.fixture
def world() -> LevelState:
    return LevelState()


@pytest.fixture
def textures() -> Textures:
    x, y = np.indices((TEX_SIZE, TEX_SIZE))
    return Textures(
        samples={
            "floor": np.stack((20 + x * 3, 30 + y * 2, 40 + x + y), axis=-1).astype(np.float32),
            "ceil": np.stack((15 + x * 2, 10 + y * 3, 20 + x + y), axis=-1).astype(np.float32),
            "door": np.full((TEX_SIZE, TEX_SIZE, 3), (100, 120, 140), np.float32),
        }
    )


def assert_color(
    screen: pygame.Surface, point: tuple[int, int], expected: tuple[int, int, int]
) -> None:
    """Brightness moves in steps, each within one color level of continuous shading."""
    assert screen.get_at(point)[:3] == pytest.approx(expected, abs=1), point


def test_sampled_pixels_match_recorded_baseline(
    screen: pygame.Surface, textures: Textures, world: LevelState
) -> None:
    # Baseline pixels cross-checked against a per-pixel scalar reference,
    # with coordinate-coded textures so shifts, wrapping, shading and x/y
    # swaps are observable.
    points = (
        (0, 0),
        (173, 61),
        (512, 200),
        (1023, 333),
        (91, 385),
        (780, 527),
        (411, 703),
        (1023, 767),
    )
    cases = (
        (
            (1.5, 1.5, 0.0, EYE_HEIGHT),
            (
                (73, 173, 103),
                (94, 14, 60),
                (75, 90, 75),
                (8, 79, 34),
                (13, 6, 10),
                (43, 55, 56),
                (141, 69, 98),
                (107, 35, 70),
            ),
        ),
        (
            (5.125, 8.375, 1.9, 0.7),
            (
                (45, 18, 37),
                (31, 32, 35),
                (97, 104, 92),
                (26, 111, 56),
                (21, 12, 15),
                (131, 75, 95),
                (144, 29, 79),
                (172, 77, 112),
            ),
        ),
        (
            (1.5, 1.5, 3.9, 0.9),
            (
                (48, 92, 64),
                (46, 83, 59),
                (37, 47, 43),
                (13, 153, 66),
                (3, 8, 7),
                (13, 30, 31),
                (141, 45, 85),
                (166, 83, 113),
            ),
        ),
        (
            (3.25, 6.75, 6.2, 0.25),
            (
                (90, 137, 99),
                (121, 163, 123),
                (47, 80, 57),
                (3, 14, 8),
                (2, 18, 12),
                (124, 30, 73),
                (174, 105, 128),
                (161, 150, 146),
            ),
        ),
    )
    for (px, py, pa, eye), colors in (*cases, cases[0]):
        screen.fill((1, 2, 3))
        draw_floor_ceiling(world, screen, px, py, pa, textures, eye)
        for point, color in zip(points, colors, strict=True):
            assert_color(screen, point, color)
        assert not screen.get_locked()


def test_lines_facing_the_camera_stay_straight(screen: pygame.Surface, world: LevelState) -> None:
    # Texel column 0 marks every integer x on the floor and ceiling. Facing
    # +x, each mark lies at one perpendicular distance, so every screen
    # column must show it on the same rows; unit-length rays bent them.
    stripes = np.zeros((TEX_SIZE, TEX_SIZE, 3), np.float32)
    stripes[0] = 255
    textures: Textures = Textures(samples={"floor": stripes, "ceil": stripes, "door": stripes})
    screen.fill((0, 0, 0))
    draw_floor_ceiling(world, screen, 1.5, 1.5, 0.0, textures)
    pixels: np.typing.NDArray[np.uint8] = pygame.surfarray.array3d(screen)
    marked = pixels.any(axis=2)
    assert marked[WIDTH // 2].any()
    np.testing.assert_array_equal(marked, np.broadcast_to(marked[WIDTH // 2], marked.shape))


def test_door_ceiling_updates_after_level_layout_changes(
    screen: pygame.Surface, textures: Textures, world: LevelState
) -> None:
    # This pixel looks up at tile (3, 1). Mutate the door list to catch a stale mask.
    for doors, color in (
        ([], (75, 90, 75)),
        ([(3, 1)], (55, 66, 77)),
        ([(4, 1)], (75, 90, 75)),
        ([(3, 1)], (55, 66, 77)),
        ([], (75, 90, 75)),
    ):
        world.door_positions[:] = doors
        draw_floor_ceiling(world, screen, 1.5, 1.5, 0.0, textures)
        assert_color(screen, (512, 200), color)


def test_replacing_textures_refreshes_cached_samples(
    screen: pygame.Surface, textures: Textures, world: LevelState
) -> None:
    dark_textures: Textures = Textures(
        samples={key: np.zeros_like(value) for key, value in textures.samples.items()}
    )
    draw_floor_ceiling(world, screen, 1.5, 1.5, 0.0, textures)
    draw_floor_ceiling(world, screen, 1.5, 1.5, 0.0, dark_textures)
    assert screen.get_at((512, 200))[:3] == (0, 0, 0)
    assert screen.get_at((411, 703))[:3] == (0, 0, 0)
    draw_floor_ceiling(world, screen, 1.5, 1.5, 0.0, textures)
    assert_color(screen, (512, 200), (75, 90, 75))
    assert_color(screen, (411, 703), (141, 69, 98))


def test_reused_buffers_render_to_a_new_surface(textures: Textures, world: LevelState) -> None:
    # Reuse the same world's cached buffers across surfaces with different pixel formats.
    for bits in (24, 32):
        screen = pygame.Surface((WIDTH, HEIGHT), depth=bits)
        screen.fill((1, 2, 3))
        draw_floor_ceiling(world, screen, 1.5, 1.5, 0.0, textures)
        assert_color(screen, (512, 200), (75, 90, 75))
        assert_color(screen, (411, 703), (141, 69, 98))
        assert not screen.get_locked()


def test_full_screen_wall_skips_all_floor_and_ceiling_rows(
    screen: pygame.Surface, textures: Textures, world: LevelState
) -> None:
    world.maze[1][1] = FLOOR_TILE
    walls = cast_rays(world, 1.5, 1.5, 0.0)
    before = pygame.image.tobytes(screen, "RGB")
    draw_floor_ceiling(world, screen, 1.5, 1.5, 0.0, textures, walls=walls)
    assert pygame.image.tobytes(screen, "RGB") == before


@pytest.mark.parametrize("eye", (EYE_HEIGHT, EYE_HEIGHT + 0.4), ids=("standing", "jumping"))
def test_skipping_hidden_rows_preserves_view_through_partial_obstacles(
    screen: pygame.Surface, textures: Textures, world: LevelState, depth: DepthBuffer, eye: float
) -> None:
    # Only the opening above the barrier and below the door reveals the far wall.
    world.maze[5][2:8] = [FLOOR_TILE, BARRIER_TILE, DOOR_TILE, FLOOR_TILE, FLOOR_TILE, FLOOR_TILE]
    world.door_positions = [(4, 5)]
    doors: DoorAnimMap = {(4, 5): {"phase": "opening", "progress": 0.75, "timer": 0}}
    walls = cast_rays(world, 2.5, 5.5, 0.0, doors)
    screen.fill(BACKGROUND)
    expected = screen.copy()
    draw_floor_ceiling(world, expected, 2.5, 5.5, 0.0, textures, eye)
    draw_floor_ceiling(world, screen, 2.5, 5.5, 0.0, textures, eye, walls=walls)
    for row in (HEIGHT // 2 - 1, HEIGHT // 2 + 1):
        assert screen.get_at((WIDTH // 2, row))[:3] == BACKGROUND
    for target in (expected, screen):
        draw_3d(target, walls, depth, wall_textures(), eye, doors)
    assert pygame.image.tobytes(screen, "RGB") == pygame.image.tobytes(expected, "RGB")


@pytest.mark.parametrize("progress", (None, 0.4, 0.9, 1.0), ids=("shut", "moving", "high", "open"))
def test_shortcuts_never_change_the_finished_view_of_a_door(
    progress: float | None, screen: pygame.Surface, textures: Textures, depth: DepthBuffer
) -> None:
    state = GameState(seed=0)
    start_level(state, 1)
    world = state.world
    for col, row in world.door_positions[:2]:
        doors: DoorAnimMap = {}
        if progress is not None:
            doors[col, row] = DoorAnim(phase="opening", progress=progress, timer=0)
        world.maze[row][col] = FLOOR_TILE if progress == 1.0 else DOOR_TILE
        dx, dy = (1, 0) if world.maze[row][col - 1] == FLOOR_TILE else (0, 1)
        # Up close, the ceiling inside the doorway shows below a door that is nearly up.
        for distance, turn in ((0.8, 0.0), (0.8, 0.5), (1.4, -0.2)):
            px, py = col + 0.5 - dx * distance, row + 0.5 - dy * distance
            pa = math.atan2(dy, dx) + turn
            walls = cast_rays(world, px, py, pa, doors)
            expected = screen.copy()
            draw_floor_ceiling(world, expected, px, py, pa, textures)
            draw_floor_ceiling(world, screen, px, py, pa, textures, walls=walls, door_anim=doors)
            assert pygame.image.tobytes(screen, "RGB") != pygame.image.tobytes(expected, "RGB")
            for target in (expected, screen):
                draw_3d(target, walls, depth, wall_textures(), door_anim=doors)
            assert pygame.image.tobytes(screen, "RGB") == pygame.image.tobytes(expected, "RGB")
