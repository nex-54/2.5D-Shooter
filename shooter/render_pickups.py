"""Draw animated health and weapon pickups with wall clipping."""

from __future__ import annotations

import math

import pygame

from shooter.constants import HEIGHT, MAX_DEPTH, WEAPONS
from shooter.entities import HealthPack, WeaponPickup
from shooter.occlusion import DepthBuffer
from shooter.render_projection import Camera, depth_shade, eye_row, project, shade_color
from shooter.render_weapon_icons import draw_weapon_icon


def draw_health_pack(
    screen: pygame.Surface, pack: HealthPack, camera: Camera, z_buffer: DepthBuffer
) -> None:
    """Draw a health pack as a floating 3D cross."""
    if not pack.active:
        return
    view = project(camera, pack.x, pack.y, min_dist=0.3, max_dist=MAX_DEPTH, fov_margin=0.2)
    if view is None:
        return
    corrected, screen_x = view
    size = max(int(HEIGHT / corrected * 0.25), 6)
    bob = int(math.sin(pack.anim_time) * size * 0.15)
    cy = eye_row(corrected, camera.eye_height) + bob

    shade = depth_shade(corrected, 0.4)

    bounds = pygame.Rect(screen_x - size // 2, cy - size // 2, size, size)
    with z_buffer.sprite(screen, bounds, corrected) as layer:
        if layer is None:
            return
        target, origin_x, origin_y = layer
        screen_x -= origin_x
        cy -= origin_y
        box_s = size
        pygame.draw.rect(
            target,
            shade_color((220, 220, 220), shade),
            (screen_x - box_s // 2, cy - box_s // 2, box_s, box_s),
        )
        cross_w = max(size // 5, 2)
        cross_h = size * 3 // 4
        cross_color = shade_color((200, 30, 30), shade)
        pygame.draw.rect(
            target, cross_color, (screen_x - cross_w // 2, cy - cross_h // 2, cross_w, cross_h)
        )
        pygame.draw.rect(
            target, cross_color, (screen_x - cross_h // 2, cy - cross_w // 2, cross_h, cross_w)
        )

        glow = int(abs(math.sin(pack.anim_time * 2)) * 80 + 40)
        pygame.draw.rect(
            target,
            (glow, glow, glow),
            (screen_x - box_s // 2, cy - box_s // 2, box_s, box_s),
            1,
        )


def draw_weapon_pickup(
    screen: pygame.Surface, pack: WeaponPickup, camera: Camera, z_buffer: DepthBuffer
) -> None:
    """Draw a weapon pickup as a floating gun silhouette with a color-coded halo."""
    if not pack.active:
        return
    view = project(camera, pack.x, pack.y, min_dist=0.3, max_dist=MAX_DEPTH, fov_margin=0.2)
    if view is None:
        return
    corrected, screen_x = view
    size = max(int(HEIGHT / corrected * 0.42), 14)
    bob = int(math.sin(pack.anim_time * 1.5) * size * 0.1)
    cy = eye_row(corrected, camera.eye_height) + bob
    shade = depth_shade(corrected, 0.4)

    base = WEAPONS[pack.weapon_type].color
    pulse = abs(math.sin(pack.anim_time * 2))
    halo_r = int(size * (1.0 + pulse * 0.25))
    bounds = pygame.Rect(screen_x - halo_r, cy - halo_r, halo_r * 2, halo_r * 2)
    with z_buffer.sprite(screen, bounds, corrected) as layer:
        if layer is None:
            return
        target, origin_x, origin_y = layer
        screen_x -= origin_x
        cy -= origin_y
        # Close pickups can project far beyond the viewport. Keep the
        # original circle geometry, but allocate only its visible region.
        visible_bounds = bounds.move(-origin_x, -origin_y).clip(target.get_clip())
        center = (screen_x - visible_bounds.x, cy - visible_bounds.y)
        halo_surf = pygame.Surface(visible_bounds.size, pygame.SRCALPHA)
        pygame.draw.circle(
            halo_surf,
            (base[0], base[1], base[2], int(110 + pulse * 50)),
            center,
            halo_r,
        )
        pygame.draw.circle(
            halo_surf,
            (base[0], base[1], base[2], int(60 + pulse * 40)),
            center,
            halo_r,
            max(1, halo_r // 8),
        )
        target.blit(halo_surf, visible_bounds.topleft)

        draw_weapon_icon(target, pack.weapon_type, screen_x, cy, size, shade)
