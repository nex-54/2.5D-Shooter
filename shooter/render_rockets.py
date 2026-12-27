"""Draw flying rockets and expanding explosions with wall clipping."""

from __future__ import annotations

import math

import pygame

from shooter.constants import EXPLOSION_DURATION, HEIGHT
from shooter.entities import Rocket
from shooter.occlusion import DepthBuffer
from shooter.render_projection import Camera, eye_row, project


def draw_rocket(
    screen: pygame.Surface, rocket: Rocket, camera: Camera, z_buffer: DepthBuffer
) -> None:
    """Draw an in-flight rocket or its explosion burst as a billboard sprite."""
    if not rocket.alive:
        return
    view = project(camera, rocket.x, rocket.y, min_dist=0.1, fov_margin=0.25)
    if view is None:
        return
    corrected, screen_x = view
    cy = eye_row(corrected, camera.eye_height)

    if rocket.exploded:
        prog = 1.0 - max(0.0, rocket.explosion_timer) / EXPLOSION_DURATION
        prog = max(0.0, min(1.0, prog))
        base_size = int(HEIGHT / corrected * 1.6)
        radius = max(6, int(base_size * (0.35 + prog * 0.85)))
        alpha_core = max(0, int(255 * (1.0 - prog)))
        alpha_mid = max(0, int(200 * (1.0 - prog)))
        alpha_out = max(0, int(140 * (1.0 - prog)))
        # Nearby bursts can project to thousands of pixels in radius. Allocate
        # only the visible region, retaining the original circle geometry.
        bounds = pygame.Rect(screen_x - radius, cy - radius, radius * 2, radius * 2)
        with z_buffer.sprite(screen, bounds, corrected) as layer:
            if layer is None:
                return
            target, origin_x, origin_y = layer
            bounds = bounds.move(-origin_x, -origin_y)
            screen_x -= origin_x
            cy -= origin_y
            visible_bounds = bounds.clip(target.get_clip())
            if not visible_bounds:
                return
            center = (screen_x - visible_bounds.x, cy - visible_bounds.y)
            surf = pygame.Surface(visible_bounds.size, pygame.SRCALPHA)
            pygame.draw.circle(surf, (255, 90, 20, alpha_out), center, radius)
            pygame.draw.circle(surf, (255, 170, 40, alpha_mid), center, max(2, int(radius * 0.65)))
            pygame.draw.circle(
                surf, (255, 240, 180, alpha_core), center, max(1, int(radius * 0.32))
            )
            target.blit(surf, visible_bounds.topleft)
        return

    # Rocket viewed from behind — player sees the engine bell surrounded
    # by fins, with an exhaust plume radiating toward the camera.
    size = max(10, min(int(HEIGHT / corrected * 0.45), HEIGHT // 2))
    flicker = math.sin(rocket.trail_phase * 4.0) * 0.15 + 1.0

    glow_r = int(size * 1.2 * flicker)
    bounds = pygame.Rect(screen_x - glow_r, cy - glow_r, glow_r * 2, glow_r * 2)
    with z_buffer.sprite(screen, bounds, corrected) as layer:
        if layer is None:
            return
        target, origin_x, origin_y = layer
        screen_x -= origin_x
        cy -= origin_y
        glow = pygame.Surface((glow_r * 2, glow_r * 2), pygame.SRCALPHA)
        pygame.draw.circle(glow, (255, 110, 30, 80), (glow_r, glow_r), glow_r)
        pygame.draw.circle(glow, (255, 160, 50, 130), (glow_r, glow_r), max(2, int(glow_r * 0.65)))
        target.blit(glow, (screen_x - glow_r, cy - glow_r))

        fin_len = size // 2
        fin_thick = max(2, size // 6)
        fin_col = (70, 70, 80)
        fin_edge = (110, 110, 120)
        pygame.draw.rect(
            target,
            fin_col,
            (screen_x - size // 2 - fin_len, cy - fin_thick // 2, fin_len, fin_thick),
        )
        pygame.draw.rect(
            target, fin_col, (screen_x + size // 2, cy - fin_thick // 2, fin_len, fin_thick)
        )
        pygame.draw.rect(
            target,
            fin_col,
            (screen_x - fin_thick // 2, cy - size // 2 - fin_len, fin_thick, fin_len),
        )
        pygame.draw.rect(
            target, fin_col, (screen_x - fin_thick // 2, cy + size // 2, fin_thick, fin_len)
        )
        pygame.draw.line(
            target,
            fin_edge,
            (screen_x - size // 2 - fin_len, cy),
            (screen_x - size // 2, cy),
            1,
        )
        pygame.draw.line(
            target,
            fin_edge,
            (screen_x + size // 2, cy),
            (screen_x + size // 2 + fin_len, cy),
            1,
        )

        body_r = size // 2
        pygame.draw.circle(target, (170, 170, 180), (screen_x, cy), body_r)
        # Shading: lit from upper-left.
        pygame.draw.circle(
            target,
            (210, 210, 220),
            (screen_x - body_r // 3, cy - body_r // 3),
            max(1, body_r // 2),
        )
        pygame.draw.circle(target, (120, 120, 130), (screen_x, cy), body_r, max(1, body_r // 8))

        bell_r = max(3, int(body_r * 0.6))
        pygame.draw.circle(target, (30, 30, 35), (screen_x, cy), bell_r)
        pygame.draw.circle(target, (60, 60, 65), (screen_x, cy), bell_r, 1)

        plume_r = max(2, int(bell_r * (0.75 + 0.25 * flicker)))
        plume = pygame.Surface((plume_r * 2, plume_r * 2), pygame.SRCALPHA)
        pygame.draw.circle(plume, (255, 180, 60, 230), (plume_r, plume_r), plume_r)
        pygame.draw.circle(
            plume, (255, 230, 140, 255), (plume_r, plume_r), max(1, int(plume_r * 0.65))
        )
        pygame.draw.circle(
            plume, (255, 255, 220, 255), (plume_r, plume_r), max(1, int(plume_r * 0.3))
        )
        target.blit(plume, (screen_x - plume_r, cy - plume_r))
