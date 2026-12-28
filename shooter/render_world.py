"""
3D world rendering: textured floor, ceiling, and wall columns.

Consumes raycast output (from raycaster.cast_rays) and the textures dict
(from textures.generate_textures) and paints the perspective view.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache

import numpy as np
import pygame
from numpy.typing import NDArray

from shooter.constants import (
    EYE_HEIGHT,
    HALF_VIEW_WIDTH,
    HEIGHT,
    TEX_SIZE,
    WIDTH,
)
from shooter.map import (
    BARRIER_HEIGHT,
    BARRIER_TILE,
    DOOR_TILE,
    EXIT_TILE,
    MAP_H,
    MAP_W,
    LevelState,
)
from shooter.occlusion import DepthBuffer
from shooter.types import BgHit, DoorAnimMap, Textures, WallColumn


def draw_floor_ceiling(
    world: LevelState,
    screen: pygame.Surface,
    px: float,
    py: float,
    pa: float,
    textures: Textures,
    eye_height: float = EYE_HEIGHT,
    *,
    walls: list[WallColumn] | None = None,
    door_anim: DoorAnimMap | None = None,
) -> None:
    """Draw the floor and ceiling, skipping most of what the next wall pass will cover."""
    horizon = HEIGHT // 2
    # The rows where each column's ceiling ends and its floor starts.
    tops = bottoms = np.full(WIDTH, horizon, dtype=np.float64)
    if walls is not None and len(walls) == WIDTH:
        # The last hit is opaque even behind barriers and retracting doors.
        # Match _project_wall_slice's rounding.
        scale = HEIGHT / np.array([w.opaque_depth for w in walls])
        tops = np.rint(horizon + (eye_height - 1.0) * scale)
        bottoms = np.rint(horizon + eye_height * scale)

    # Shut doors hide the ceiling inside their own tile. All others are in door_anim.
    doors = world.door_positions if door_anim is None else list(door_anim)
    renderer = _floor_ceiling_renderer(textures, screen)
    renderer.draw(screen, px, py, pa, eye_height, tops, bottoms, doors)


_TEX_SHIFT = TEX_SIZE.bit_length() - 1


class _FloorCeilingRenderer:
    """Draw textured rows in small batches, looking up each pixel's finished color."""

    # 32 rows keep the working buffers near 1 MiB at the default resolution.
    _BATCH_ROWS = 32
    # Brightness falls with distance to a minimum. This many steps between the two keep
    # every color within one level (of 255) of continuous shading.
    _DARKEST = 0.12
    _SHADES = 128

    def __init__(self, textures: Textures, screen: pygame.Surface) -> None:
        self.textures = textures
        self.pixel_format = screen.get_masks()

        # Floor, ceiling, and darkened door frame texels, repeated for each shade.
        # Textures are generated once at startup and remain unchanged thereafter.
        atlas = np.concatenate(
            (
                textures.samples["floor"].reshape(-1, 3),
                textures.samples["ceil"].reshape(-1, 3),
                (textures.samples["door"] * 0.65).reshape(-1, 3),
            )
        )
        shades = np.linspace(self._DARKEST, 1.0, self._SHADES, dtype=np.float32)
        shaded = (atlas * shades[:, None, None]).astype(np.uint8)
        # Let pygame convert the colors to the screen's own pixel values.
        table = pygame.Surface(shaded.shape[:2], 0, screen)
        pygame.surfarray.blit_array(table, shaded)
        self.atlas_size = len(atlas)
        self.colors: NDArray[np.int32] = pygame.surfarray.array2d(table).ravel()

        size = self._BATCH_ROWS * WIDTH
        self.scaled: NDArray[np.float64] = np.empty(size, dtype=np.float64)
        self.texels_x: NDArray[np.intp] = np.empty(size, dtype=np.intp)
        self.texels_y: NDArray[np.intp] = np.empty(size, dtype=np.intp)
        self.pixels: NDArray[np.int32] = np.empty(size, dtype=self.colors.dtype)
        # Each column's place on the view plane at depth 1, matching raycaster.cast_rays.
        self.plane_offsets: NDArray[np.float64] = np.linspace(
            -HALF_VIEW_WIDTH, HALF_VIEW_WIDTH, WIDTH, endpoint=False
        )

    def draw(
        self,
        screen: pygame.Surface,
        px: float,
        py: float,
        pa: float,
        eye_height: float,
        tops: NDArray[np.float64],
        bottoms: NDArray[np.float64],
        doors: list[tuple[int, int]],
    ) -> None:
        horizon = HEIGHT // 2
        rows = np.arange(HEIGHT)
        # Rows above the horizon meet the ceiling and rows below meet the floor, at the
        # distance where that plane's gap to the eye projects. The horizon itself is
        # skipped; avoid dividing by zero there.
        gaps = np.where(rows < horizon, 1.0 - eye_height, eye_height)
        dists = HEIGHT * gaps / np.maximum(np.abs(rows - horizon), 1)
        shades = np.clip(1.0 - dists * 0.07, self._DARKEST, 1.0)
        steps = np.rint((shades - self._DARKEST) / (1.0 - self._DARKEST) * (self._SHADES - 1))
        # Where each row's texels start in the color table.
        offsets = steps.astype(np.intp) * self.atlas_size
        offsets[:horizon] += TEX_SIZE**2

        # The ceiling inside a doorway uses the door frame's texels instead.
        door_frames: NDArray[np.intp] | None = None
        if doors:
            door_frames = np.zeros(MAP_W * MAP_H, dtype=np.intp)
            for col, row in doors:
                door_frames[col * MAP_H + row] = TEX_SIZE**2

        # Row distances are perpendicular to the view direction, like wall
        # depths, so rays run to a flat camera plane instead of unit length.
        # Unit rays bend floor lines into arcs and misalign them with walls.
        cos_a, sin_a = math.cos(pa), math.sin(pa)
        ray_x = (cos_a - sin_a * self.plane_offsets) * TEX_SIZE
        ray_y = (sin_a + cos_a * self.plane_offsets) * TEX_SIZE

        ceiling_end = int(tops.max())
        floor_start = max(horizon + 1, int(bottoms.min()))
        for start, end in ((0, ceiling_end), (floor_start, HEIGHT)):
            for y in range(start, end, self._BATCH_ROWS):
                stop = min(y + self._BATCH_ROWS, end)
                # In these rows, everything beyond the outermost visible columns is wall.
                visible = np.flatnonzero(tops > y if y < horizon else bottoms < stop)
                left, right = int(visible[0]), int(visible[-1]) + 1
                texels = self._find_texels(
                    dists[y:stop, None],
                    (ray_x[left:right], ray_y[left:right]),
                    (px * TEX_SIZE, py * TEX_SIZE),
                    door_frames if y < horizon else None,
                )
                texels += offsets[y:stop, None]
                pixels = self.pixels[: texels.size].reshape(texels.shape)
                # mode='clip' avoids np.take's default temporary output buffer;
                # the texels are always inside the table.
                np.take(self.colors, texels, out=pixels, mode="clip")
                area = screen.subsurface((left, y, right - left, stop - y))
                pygame.surfarray.blit_array(area, pixels.T)

    def _find_texels(
        self,
        dists: NDArray[np.float64],
        rays: tuple[NDArray[np.float64], NDArray[np.float64]],
        origin: tuple[float, float],
        door_frames: NDArray[np.intp] | None,
    ) -> NDArray[np.intp]:
        """Follow rays from the origin, in texels, to an index within the repeating texture."""
        shape = len(dists), len(rays[0])
        size = shape[0] * shape[1]
        scaled = self.scaled[:size].reshape(shape)
        x, y = self.texels_x[:size].reshape(shape), self.texels_y[:size].reshape(shape)
        for texels, ray, start in zip((x, y), rays, origin, strict=True):
            np.multiply(dists, ray, out=scaled)
            np.add(scaled, start, out=scaled)
            np.copyto(texels, scaled, casting="unsafe")

        # Shifting and masking are fast division and modulo by a power of two.
        frames: NDArray[np.intp] | None = None
        if door_frames is not None:
            # Tiles beyond the map can alias others, but the outer walls always hide them.
            tiles = (x >> _TEX_SHIFT) * MAP_H + (y >> _TEX_SHIFT)
            frames = np.take(door_frames, tiles, mode="clip")
        np.bitwise_and(x, TEX_SIZE - 1, out=x)
        np.bitwise_and(y, TEX_SIZE - 1, out=y)
        np.multiply(x, TEX_SIZE, out=x)
        np.add(x, y, out=x)
        if frames is not None:
            np.add(x, frames, out=x)
        return x


_fc_renderer: _FloorCeilingRenderer | None = None


def _floor_ceiling_renderer(tex: Textures, screen: pygame.Surface) -> _FloorCeilingRenderer:
    """Keep the cache bounded to one texture set and pixel format."""
    global _fc_renderer
    if (
        _fc_renderer is None
        or _fc_renderer.textures is not tex
        or _fc_renderer.pixel_format != screen.get_masks()
    ):
        _fc_renderer = _FloorCeilingRenderer(tex, screen)
    return _fc_renderer


_TEXTURE_NAMES = {EXIT_TILE: "exit", BARRIER_TILE: "barrier", DOOR_TILE: "door"}
type _ShadeStrip = Callable[[pygame.Surface, int, int, int], pygame.Surface]
# Shaded texels, scaled height, destination row, rows to skip, rows to copy.
type _WallSlice = tuple[pygame.Surface, int, int, int, int]


def _shade_strip(strip: pygame.Surface, shade: int, first: int, last: int) -> pygame.Surface:
    # Nearest-neighbor scaling repeats texels, so shade each source texel just once.
    if first or last != TEX_SIZE:
        strip = strip.subsurface((0, first, 1, last - first))
    shaded = strip.copy()
    # Unlike scaling, copying keeps the source clip and can re-enable pixel alpha.
    shaded.set_clip(None)
    if strip.get_masks()[3] and strip.get_alpha() is None:
        shaded.set_alpha(None)
    shaded.fill((shade, shade, shade), special_flags=pygame.BLEND_RGB_MULT)
    return shaded


def _project_wall_slice(
    x: int,
    hit: WallColumn | BgHit,
    z_buffer: DepthBuffer,
    eye_height: float,
    tex: Textures,
    door_anim: DoorAnimMap | None,
    shade_strip: _ShadeStrip,
) -> _WallSlice | None:
    depth, offset, side, hit_tile = hit.depth, hit.offset, hit.side, hit.tile
    door_progress = 0.0
    if hit_tile == DOOR_TILE and door_anim is not None:
        anim = door_anim.get(hit.tile_coords)
        if anim is not None:
            door_progress = anim["progress"]

    # Project world heights (floor 0, ceiling 1) from the eye to screen rows.
    # Barriers stand on the floor. Doors retract into the ceiling, so the slab
    # rises by its progress and the ceiling cuts off whatever passes above it.
    scale = HEIGHT / depth
    horizon = HEIGHT // 2
    slab_h = BARRIER_HEIGHT if hit_tile == BARRIER_TILE else 1.0
    tex_top = horizon + (eye_height - door_progress - slab_h) * scale
    bottom = round(horizon + (eye_height - door_progress) * scale)
    if door_progress > 0:
        y = round(horizon + (eye_height - 1.0) * scale)
    else:
        y = round(tex_top)

    vis_top = y if y > 0 else 0
    vis_bot = bottom if bottom < HEIGHT else HEIGHT
    if vis_bot <= vis_top:
        return None
    if hit_tile == BARRIER_TILE or door_progress > 0:
        z_buffer.block_column(x, 1, depth, vis_top, vis_bot)

    shade = max(30, 255 - int(depth * 18))
    if side == 1:
        shade = int(shade * 0.7)
    tx = int(offset * TEX_SIZE) % TEX_SIZE
    strip = tex.columns[_TEXTURE_NAMES.get(hit_tile, "wall")][tx]
    slab_px = slab_h * scale
    if slab_px <= 2 * HEIGHT:
        first, last = 0, TEX_SIZE
        strip_top = round(tex_top) if door_progress > 0 else y
        height = bottom - strip_top
    else:
        # Scale only the texels that reach the screen; a wall just in front
        # of the camera projects several screens tall.
        texel_h = slab_px / TEX_SIZE
        first = max(0, int((vis_top - tex_top) / texel_h))
        last = min(TEX_SIZE, math.ceil((vis_bot - tex_top) / texel_h))
        strip_top = round(tex_top + first * texel_h)
        strip_bot = round(tex_top + last * texel_h)
        height = max(strip_bot, vis_bot) - strip_top
    shaded = shade_strip(strip, shade, first, last)
    return shaded, height, vis_top, vis_top - strip_top, vis_bot - vis_top


def _can_merge(layers: list[_WallSlice]) -> bool:
    # A single texel very near the camera can project many screens tall. Keep
    # it narrow. Alpha blending also requires the original column-by-column order.
    for strip, height, _, _, _ in layers:
        if height > 2 * HEIGHT or strip.get_alpha() is not None:
            return False
    return True


def draw_3d(
    screen: pygame.Surface,
    walls: list[WallColumn],
    z_buffer: DepthBuffer,
    textures: Textures,
    eye_height: float = EYE_HEIGHT,
    door_anim: DoorAnimMap | None = None,
) -> None:
    """Render walls and record the depth of their visible vertical spans."""
    z_buffer.start_frame(walls)
    # Texture columns can change between frames. Keep both caches local to this draw.
    shade_strip = lru_cache(maxsize=2 * TEX_SIZE)(_shade_strip)

    @lru_cache(maxsize=2 * TEX_SIZE)
    def scale_column(strip: pygame.Surface, height: int) -> pygame.Surface:
        return pygame.transform.scale(strip, (2, height))

    def draw_run(left: int, right: int, layers: list[_WallSlice]) -> None:
        # Retain the original one-pixel overlap at the right edge of every run.
        width = right - left + 1
        for strip, height, y, skip, rows in layers:
            # A moving foreground can break a run even as its background repeats.
            if width == 2 and (len(layers) > 1 or height > 2 * HEIGHT):
                scaled = scale_column(strip, height)
            else:
                scaled = pygame.transform.scale(strip, (width, height))
            screen.blit(scaled, (left, y), (0, skip, width, rows))

    start = 0
    previous: list[_WallSlice] = []
    for x, wall in enumerate(walls):
        # Project and record depth for every ray, even when rounded screen pixels
        # match. Only identical stacks can be painted together, far to near.
        hits = (*reversed(wall.bg_hits), wall) if wall.bg_hits else (wall,)
        layers: list[_WallSlice] = []
        for hit in hits:
            layer = _project_wall_slice(
                x, hit, z_buffer, eye_height, textures, door_anim, shade_strip
            )
            if layer is not None:
                layers.append(layer)
        if layers != previous or not _can_merge(layers):
            draw_run(start, x, previous)
            start, previous = x, layers
    draw_run(start, len(walls), previous)
