"""Wall batches must paint the same pixels and keep each ray's depth."""

import math
from unittest.mock import patch

import numpy as np
import pygame
import pytest

from shooter.constants import HEIGHT, TEX_SIZE, WIDTH
from shooter.map import BARRIER_TILE, DOOR_TILE, EXIT_TILE, FLOOR_TILE, WALL_TILE, LevelState
from shooter.occlusion import DepthBuffer
from shooter.raycaster import cast_rays
from shooter.render_world import draw_3d
from shooter.types import BgHit, DoorAnim, WallColumn
from tests.support import wall_textures


def test_matching_pixels_share_a_blit_but_keep_distinct_depths(
    screen: pygame.Surface, depth: DepthBuffer
) -> None:
    textures = wall_textures()
    strip = textures.columns["wall"][0]
    for y in range(TEX_SIZE):
        strip.set_at((0, y), (y * 4, 255 - y * 3, y + 10))
    # The depths differ, but both edges round to the same rows and the shade
    # changes only where the ray hits the other side of the wall.
    walls = [WallColumn(2.0 + x * 0.0001, 0.0, x // 6, WALL_TILE, (), (4, 5)) for x in range(12)]
    expected = screen.copy()
    for x, wall in enumerate(walls):
        scaled = pygame.transform.scale(strip, (2, HEIGHT // 2))
        shade = 219 if wall.side == 0 else 153
        scaled.fill((shade, shade, shade), special_flags=pygame.BLEND_RGB_MULT)
        expected.blit(scaled, (x, HEIGHT // 4))

    with patch("pygame.transform.scale", wraps=pygame.transform.scale) as scale:
        draw_3d(screen, walls, depth, textures)

    assert [call.args[1] for call in scale.call_args_list] == [(7, HEIGHT // 2)] * 2
    assert pygame.image.tobytes(screen, "RGB") == pygame.image.tobytes(expected, "RGB")
    for x, wall in enumerate(walls):
        assert np.all(depth.pixels[x] == np.float32(wall.depth))
    assert np.isinf(depth.pixels[len(walls) :]).all()


@pytest.mark.parametrize("mode", ("clipped", "alpha-disabled", "alpha-enabled"))
def test_wall_shading_matches_scaling_first_without_changing_the_source(
    mode: str, screen: pygame.Surface, depth: DepthBuffer
) -> None:
    textures = wall_textures()
    strip = pygame.Surface((1, TEX_SIZE), 0 if mode == "clipped" else pygame.SRCALPHA)
    strip.fill((200, 120, 80, 127))
    if mode == "clipped":
        strip.set_clip((0, TEX_SIZE // 4, 1, TEX_SIZE // 2))
    elif mode == "alpha-disabled":
        strip.set_alpha(None)
    textures.columns["wall"] = [strip] * TEX_SIZE
    clip, alpha = strip.get_clip(), strip.get_alpha()
    pixels = pygame.image.tobytes(strip, "RGBA")

    wall = WallColumn(2.0, 0.0, 0, WALL_TILE, (), (4, 5))
    expected = screen.copy()
    scaled = pygame.transform.scale(strip, (2, HEIGHT // 2))
    scaled.fill((219, 219, 219), special_flags=pygame.BLEND_RGB_MULT)
    for x in range(3):
        expected.blit(scaled, (x, HEIGHT // 4))

    draw_3d(screen, [wall] * 3, depth, textures)

    assert pygame.image.tobytes(screen, "RGB") == pygame.image.tobytes(expected, "RGB")
    assert (strip.get_clip(), strip.get_alpha()) == (clip, alpha)
    assert pygame.image.tobytes(strip, "RGBA") == pixels


def test_extreme_close_up_keeps_oversized_texels_narrow(
    screen: pygame.Surface, depth: DepthBuffer
) -> None:
    # Approaching the unlocked exit can put the camera closer than the usual
    # collision margin. Even a single texel may then span several screens.
    wall = WallColumn(0.005, 0.5, 0, EXIT_TILE, (), (19, 5))
    with patch("pygame.transform.scale", wraps=pygame.transform.scale) as scale:
        draw_3d(screen, [wall] * 32, depth, wall_textures())
    scale.assert_called_once()
    width, height = scale.call_args.args[1]
    assert height > 2 * HEIGHT
    assert width == 2


@pytest.mark.parametrize("eye", (0.5, 0.9), ids=("standing", "jumping"))
@pytest.mark.parametrize("alpha", (None, 128), ids=("opaque", "translucent"))
def test_stacked_columns_match_individually_painted_rays(
    eye: float, alpha: int | None, screen: pygame.Surface, depth: DepthBuffer
) -> None:
    textures = wall_textures()
    door = pygame.Surface((1, TEX_SIZE))
    door.fill((90, 130, 210))
    door.set_alpha(alpha)
    textures.columns["door"] = [door] * TEX_SIZE
    doors = {(4, 5): DoorAnim(phase="opening", progress=0.6, timer=0)}
    barrier = BgHit(2.5, 0.0, 0, BARRIER_TILE, (5, 5))
    walls: list[WallColumn] = []
    for side in (0, 1):
        # Only the far wall changes. Its color shows in the opening between
        # the door and barrier, so the two stacks cannot share one blit.
        back = BgHit(3.5, 0.0, side, WALL_TILE, (6, 5))
        walls.extend([WallColumn(1.5, 0.0, 0, DOOR_TILE, (barrier, back), (4, 5))] * 4)

    draw_3d(screen, walls, depth, textures, eye, doors)
    expected = pygame.Surface(screen.get_size())
    single = DepthBuffer()
    for x, wall in enumerate(walls):
        area = expected.subsurface((x, 0, 2, HEIGHT))
        draw_3d(area, [wall], single, textures, eye, doors)
        np.testing.assert_array_equal(depth.pixels[x], single.pixels[0])
    assert pygame.image.tobytes(screen, "RGB") == pygame.image.tobytes(expected, "RGB")


def test_rays_stop_at_the_map_edge_even_without_a_border_wall(world: LevelState) -> None:
    world.maze[1][0] = world.maze[1][-1] = FLOOR_TILE
    hit = cast_rays(world, 1.5, 1.5, math.pi)[WIDTH // 2]
    assert hit.tile_coords == (-1, 1)
    assert hit.tile == WALL_TILE
    assert hit.depth == pytest.approx(1.5)
