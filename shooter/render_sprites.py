"""Compose world sprites and text labels in camera-depth order."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import pygame
import pygame.freetype

from shooter.constants import MAX_DEPTH, WHITE
from shooter.entities import Enemy, HealthPack, Rocket, WeaponPickup
from shooter.occlusion import DepthBuffer
from shooter.render_enemies import draw_enemy
from shooter.render_pickups import draw_health_pack, draw_weapon_pickup
from shooter.render_projection import Camera, eye_row, project
from shooter.render_rockets import draw_rocket

__all__ = [
    "Billboard",
    "Camera",
    "draw_billboard",
    "draw_enemy",
    "draw_health_pack",
    "draw_rocket",
    "draw_weapon_pickup",
    "draw_world_sprites",
]


class Billboard(NamedTuple):
    """A world label that participates in sprite depth ordering."""

    label: str
    x: float
    y: float
    bg_color: tuple[int, int, int]


def draw_world_sprites(
    screen: pygame.Surface,
    camera: Camera,
    z_buffer: DepthBuffer,
    font: pygame.freetype.Font,
    *,
    enemies: Sequence[Enemy] = (),
    health_packs: Sequence[HealthPack] = (),
    weapon_pickups: Sequence[WeaponPickup] = (),
    rockets: Sequence[Rocket] = (),
    billboards: Sequence[Billboard] = (),
) -> None:
    """Draw all world sprites back to front, sharing the wall clipping buffer."""
    sprites: list[Enemy | HealthPack | WeaponPickup | Rocket | Billboard] = [
        *enemies,
        *health_packs,
        *weapon_pickups,
        *rockets,
        *billboards,
    ]
    px, py = camera.x, camera.y
    cos_a, sin_a = math.cos(camera.angle), math.sin(camera.angle)
    # Camera depth matches the projection and wall buffer, unlike radial distance.
    # Stable ties leave labels over their own enemies at the same world position.
    sprites.sort(key=lambda sprite: (sprite.x - px) * cos_a + (sprite.y - py) * sin_a, reverse=True)
    for sprite in sprites:
        if isinstance(sprite, Enemy):
            draw_enemy(screen, sprite, camera, z_buffer)
        elif isinstance(sprite, HealthPack):
            draw_health_pack(screen, sprite, camera, z_buffer)
        elif isinstance(sprite, WeaponPickup):
            draw_weapon_pickup(screen, sprite, camera, z_buffer)
        elif isinstance(sprite, Rocket):
            draw_rocket(screen, sprite, camera, z_buffer)
        else:
            draw_billboard(screen, font, sprite, camera, z_buffer)


def draw_billboard(
    screen: pygame.Surface,
    font: pygame.freetype.Font,
    billboard: Billboard,
    camera: Camera,
    z_buffer: DepthBuffer,
) -> None:
    """Draw a floating text label at the billboard's world position."""
    view = project(
        camera, billboard.x, billboard.y, min_dist=0.3, max_dist=MAX_DEPTH, fov_margin=0.1
    )
    if view is None:
        return
    corrected, screen_x = view
    font_size = max(8, min(int(200 / corrected), 60))
    text_surf, text_rect = font.render(billboard.label, WHITE, size=font_size)
    tx = screen_x - text_rect.width // 2
    ty = eye_row(corrected, camera.eye_height) - text_rect.height // 2
    bg_rect = pygame.Rect(tx - 6, ty - 4, text_rect.width + 12, text_rect.height + 8)
    with z_buffer.sprite(screen, bg_rect, corrected) as layer:
        if layer is None:
            return
        target, origin_x, origin_y = layer
        local_rect = bg_rect.move(-origin_x, -origin_y)
        pygame.draw.rect(target, billboard.bg_color, local_rect)
        pygame.draw.rect(target, WHITE, local_rect, 1)
        target.blit(text_surf, (tx - origin_x, ty - origin_y))
