"""Weapon silhouettes for pickups in the world."""

from __future__ import annotations

import math

import pygame

from shooter.constants import Weapon
from shooter.render_projection import shade_color


def draw_weapon_icon(
    screen: pygame.Surface, weapon: Weapon, cx: int, cy: int, size: int, shade: float
) -> None:
    """Draw the pickup's icon at the projected center and scale."""
    if weapon == Weapon.PISTOL:
        _draw_pistol_icon(screen, cx, cy, size, shade)
    elif weapon == Weapon.SHOTGUN:
        _draw_shotgun_icon(screen, cx, cy, size, shade)
    elif weapon == Weapon.GATLING:
        _draw_gatling_icon(screen, cx, cy, size, shade)
    else:
        _draw_rocket_icon(screen, cx, cy, size, shade)


def _draw_pistol_icon(screen: pygame.Surface, cx: int, cy: int, size: int, shade: float) -> None:
    """Pistol silhouette — slide on top, grip at the rear, barrel extending right."""
    metal = shade_color((80, 80, 88), shade)
    metal_hi = shade_color((130, 130, 138), shade)
    metal_dk = shade_color((40, 40, 48), shade)
    wood = shade_color((95, 65, 40), shade)
    wood_hi = shade_color((130, 90, 55), shade)

    w = size
    h = int(size * 0.8)
    x = cx - w // 2
    y = cy - h // 2

    slide_h = max(int(h * 0.3), 3)
    pygame.draw.rect(screen, metal, (x, y, w, slide_h))
    pygame.draw.rect(screen, metal_hi, (x, y, w, max(1, slide_h // 3)))
    pygame.draw.rect(screen, metal_dk, (x, y + slide_h - 1, w, 1))
    muzzle_w = max(2, size // 10)
    pygame.draw.rect(
        screen, metal_dk, (x + w - muzzle_w, y + slide_h // 4, muzzle_w, max(1, slide_h // 2))
    )

    grip_w = max(int(w * 0.4), 3)
    grip_h = h - slide_h
    pygame.draw.rect(screen, wood, (x, y + slide_h, grip_w, grip_h))
    pygame.draw.rect(screen, wood_hi, (x, y + slide_h, max(1, grip_w // 4), grip_h))
    pygame.draw.rect(
        screen, shade_color((60, 40, 25), shade), (x + grip_w - 1, y + slide_h, 1, grip_h)
    )

    guard_w = max(int(w * 0.2), 2)
    guard_h = max(int(h * 0.22), 2)
    pygame.draw.rect(screen, metal, (x + grip_w, y + slide_h, guard_w, max(2, guard_h // 2)))
    pygame.draw.rect(
        screen,
        metal_dk,
        (x + grip_w + guard_w // 3, y + slide_h + 1, max(1, guard_w // 3), guard_h - 1),
    )


def _draw_gatling_icon(screen: pygame.Surface, cx: int, cy: int, size: int, shade: float) -> None:
    """Gatling silhouette — stubby body + cluster of barrels up front."""
    steel = shade_color((95, 95, 105), shade)
    steel_hi = shade_color((140, 140, 150), shade)
    steel_dk = shade_color((50, 50, 60), shade)
    brass = shade_color((180, 150, 60), shade)

    w = size
    h = int(size * 0.75)
    x = cx - w // 2
    y = cy - h // 2

    house_w = int(w * 0.55)
    house_h = int(h * 0.75)
    hx = x
    hy = y + (h - house_h) // 2
    pygame.draw.rect(screen, steel, (hx, hy, house_w, house_h))
    pygame.draw.rect(screen, steel_hi, (hx, hy, house_w, max(1, house_h // 4)))
    pygame.draw.rect(screen, steel_dk, (hx, hy + house_h - 1, house_w, 1))

    belt_w = max(int(w * 0.3), 3)
    belt_h = max(int(h * 0.2), 2)
    pygame.draw.rect(screen, brass, (hx + 1, hy + house_h, belt_w, belt_h))

    bc_x = x + int(w * 0.65)
    bc_r = max(int(h * 0.4), 3)
    pygame.draw.circle(screen, steel_dk, (bc_x, cy), bc_r + 1)
    pygame.draw.circle(screen, steel, (bc_x, cy), bc_r)
    if bc_r >= 4:
        for ang in (0, math.pi / 2, math.pi, 3 * math.pi / 2, math.pi / 4):
            dot = (int(bc_x + math.cos(ang) * bc_r * 0.55), int(cy + math.sin(ang) * bc_r * 0.55))
            pygame.draw.circle(screen, steel_dk, dot, max(1, bc_r // 4))

    barrels_w = int(w * 0.25)
    if barrels_w > 0:
        for off in (-bc_r // 2, 0, bc_r // 2):
            pygame.draw.rect(screen, steel, (bc_x, cy + off - 1, barrels_w, 2))


def _draw_shotgun_icon(screen: pygame.Surface, cx: int, cy: int, size: int, shade: float) -> None:
    """Shotgun silhouette — long barrel + wooden stock at the rear."""
    metal = shade_color((70, 70, 78), shade)
    metal_hi = shade_color((120, 120, 128), shade)
    metal_dk = shade_color((35, 35, 45), shade)
    wood = shade_color((110, 75, 40), shade)
    wood_hi = shade_color((150, 100, 55), shade)

    w = size
    h = int(size * 0.55)
    x = cx - w // 2
    y = cy - h // 2

    stock_w = int(w * 0.35)
    stock_h = h
    pygame.draw.rect(screen, wood, (x, y, stock_w, stock_h))
    pygame.draw.rect(screen, wood_hi, (x, y, stock_w, max(1, stock_h // 4)))
    # butt pad
    pygame.draw.rect(screen, metal_dk, (x, y, max(2, stock_w // 6), stock_h))

    recv_w = max(int(w * 0.15), 2)
    recv_h = max(int(h * 0.7), 2)
    rx = x + stock_w
    ry = y + (h - recv_h) // 2
    pygame.draw.rect(screen, metal_dk, (rx, ry, recv_w, recv_h))
    pygame.draw.rect(screen, metal, (rx, ry, recv_w, max(1, recv_h // 3)))

    pump_w = max(int(w * 0.12), 2)
    pump_h = max(int(h * 0.5), 2)
    pygame.draw.rect(screen, wood, (rx + recv_w, cy - pump_h // 2, pump_w, pump_h))

    bar_w = w - stock_w - recv_w - pump_w
    bar_h = max(int(h * 0.3), 2)
    bx = rx + recv_w + pump_w
    by = cy - bar_h // 2
    pygame.draw.rect(screen, metal, (bx, by, bar_w, bar_h))
    pygame.draw.rect(screen, metal_hi, (bx, by, bar_w, max(1, bar_h // 3)))
    pygame.draw.rect(screen, metal_dk, (bx + bar_w - 2, by, 2, bar_h))


def _draw_rocket_icon(screen: pygame.Surface, cx: int, cy: int, size: int, shade: float) -> None:
    """Rocket launcher silhouette — long olive tube with warhead tip and rear cone."""
    tube = shade_color((70, 82, 48), shade)
    tube_hi = shade_color((105, 118, 70), shade)
    tube_dk = shade_color((45, 52, 30), shade)
    warhead = shade_color((180, 60, 40), shade)
    metal_dk = shade_color((35, 35, 40), shade)

    w = size
    h = int(size * 0.45)
    x = cx - w // 2
    y = cy - h // 2

    tube_l = x + max(2, w // 8)
    tube_w = int(w * 0.7)
    pygame.draw.rect(screen, tube, (tube_l, y, tube_w, h))
    pygame.draw.rect(screen, tube_hi, (tube_l, y, tube_w, max(1, h // 4)))
    pygame.draw.rect(screen, tube_dk, (tube_l, y + h - max(1, h // 5), tube_w, max(1, h // 5)))

    tip_w = max(int(w * 0.12), 2)
    tip_x = tube_l - tip_w
    pygame.draw.polygon(
        screen,
        warhead,
        [
            (tip_x, y + 1),
            (tip_x, y + h - 1),
            (tip_x - tip_w, cy),
        ],
    )

    cone_w = max(int(w * 0.15), 2)
    cone_x = tube_l + tube_w
    pygame.draw.polygon(
        screen,
        tube_dk,
        [
            (cone_x, y),
            (cone_x + cone_w, y - max(1, h // 5)),
            (cone_x + cone_w, y + h + max(1, h // 5)),
            (cone_x, y + h),
        ],
    )
    pygame.draw.rect(screen, metal_dk, (cone_x + cone_w - 1, y, 1, h))

    sight_w = max(int(w * 0.14), 2)
    sight_h = max(int(h * 0.3), 2)
    pygame.draw.rect(screen, metal_dk, (tube_l + tube_w // 3, y - sight_h, sight_w, sight_h))

    grip_w = max(int(w * 0.1), 2)
    grip_h = max(int(h * 0.6), 3)
    pygame.draw.rect(screen, metal_dk, (tube_l + tube_w // 2, y + h, grip_w, grip_h))
