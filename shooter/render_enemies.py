"""Draw animated enemies and health bars with wall clipping."""

from __future__ import annotations

import math

import pygame

from shooter.constants import HEIGHT, WHITE
from shooter.entities import Boss, Enemy, Spider
from shooter.occlusion import DepthBuffer
from shooter.render_projection import Camera, depth_shade, floor_row, project, shade_color


def draw_enemy(screen: pygame.Surface, enemy: Enemy, camera: Camera, z_buffer: DepthBuffer) -> None:
    """Draw an enemy, clipping only pixels covered by nearer geometry."""
    if not enemy.alive:
        return
    # Body parts can extend into view even when the center is outside FOV.
    view = project(camera, enemy.x, enemy.y, min_dist=0.2, fov_margin=0.8)
    if view is None:
        return
    corrected, screen_x = view
    sprite_h = min(int(HEIGHT / corrected * enemy.sprite_scale), HEIGHT * 2)
    sprite_w = max(sprite_h // 2, 4)
    # Sprites span sprite_h above their feet, which rest on the floor.
    screen_y = floor_row(corrected, camera.eye_height) - sprite_h
    # Include arms, horns, legs and health bars in the clipping bounds.
    half_w = int(sprite_w * 1.2) + 4
    top_ext = sprite_h // 2 + 4
    bottom_ext = sprite_h + sprite_h // 4 + 4
    bounds = pygame.Rect(screen_x - half_w, screen_y - top_ext, half_w * 2, top_ext + bottom_ext)
    with z_buffer.sprite(screen, bounds, corrected) as layer:
        if layer is None:
            return
        target, origin_x, origin_y = layer
        hit = enemy.damage_timer > 0
        shade = depth_shade(corrected, 0.3)
        anim = enemy.anim_time
        if enemy.moving:
            walk_cycle = math.sin(anim * 6)
            bob_offset = int(abs(math.sin(anim * 6)) * sprite_h * 0.03)
        elif enemy.attacking:
            walk_cycle = 0
            bob_offset = 0
        else:
            walk_cycle = 0
            bob_offset = int(math.sin(anim * 2) * sprite_h * 0.015)
        attack_phase = (math.sin(anim * 8) * 0.5 + 0.5) if enemy.attacking else 0
        if isinstance(enemy, Spider):
            _draw_spider(
                target,
                enemy,
                screen_x - origin_x,
                screen_y - origin_y,
                sprite_h,
                sprite_w,
                shade,
                hit,
                anim,
                attack_phase,
            )
        else:
            _draw_humanoid(
                target,
                enemy,
                screen_x - origin_x,
                screen_y - origin_y,
                sprite_h,
                sprite_w,
                shade,
                hit,
                walk_cycle,
                bob_offset,
                attack_phase,
            )


def _draw_spider(
    screen: pygame.Surface,
    e: Enemy,
    screen_x: int,
    screen_y: int,
    sprite_h: int,
    sprite_w: int,
    shade: float,
    hit: bool,
    anim: float,
    attack_phase: float,
) -> None:
    """Draw a spider enemy sprite, its abdomen resting on the bottom of the sprite box."""
    body = shade_color(WHITE if hit else (70, 40, 20), shade)
    highlight = shade_color(WHITE if hit else (100, 60, 30), shade, 1.3)

    abd_rx = max(sprite_w * 2 // 5, 3)
    abd_ry = max(sprite_h // 5, 3)
    abd_cx = screen_x
    abd_cy = screen_y + sprite_h - abd_ry
    pygame.draw.ellipse(screen, body, (abd_cx - abd_rx, abd_cy - abd_ry, abd_rx * 2, abd_ry * 2))
    if abd_rx > 4:
        pygame.draw.ellipse(
            screen,
            highlight,
            (abd_cx - abd_rx // 2, abd_cy - abd_ry + 2, abd_rx, abd_ry * 2 // 3),
        )
    if abd_rx > 5 and not hit:
        mark_color = shade_color((200, 20, 20), shade)
        mw = max(abd_rx // 3, 2)
        mh = max(abd_ry // 2, 2)
        pygame.draw.polygon(
            screen,
            mark_color,
            [
                (abd_cx, abd_cy - mh),
                (abd_cx + mw, abd_cy),
                (abd_cx, abd_cy + mh),
                (abd_cx - mw, abd_cy),
            ],
        )

    ceph_r = max(sprite_w // 4, 3)
    ceph_cx = screen_x
    ceph_cy = abd_cy - sprite_h // 6
    pygame.draw.circle(screen, body, (ceph_cx, ceph_cy), ceph_r)
    if ceph_r > 4:
        pygame.draw.circle(
            screen, highlight, (ceph_cx - ceph_r // 4, ceph_cy - ceph_r // 4), ceph_r // 3
        )

    leg_thickness = max(2, sprite_w // 16)
    leg_color = WHITE if hit else shade_color((50, 25, 10), shade)
    for side in (-1, 1):
        for i in range(4):
            phase_off = i * 0.8 + (0.4 if side > 0 else 0)
            leg_anim = (
                math.sin(anim * 10 + phase_off) * 0.3
                if e.moving
                else math.sin(anim * 2 + phase_off) * 0.08
            )
            base_angle = -0.6 + i * 0.45
            angle = base_angle + leg_anim

            seg1_len = sprite_w * 0.45
            seg2_len = sprite_w * 0.5
            knee_x = int(ceph_cx + side * math.cos(angle) * seg1_len)
            knee_y = int(ceph_cy - abs(math.sin(angle)) * seg1_len * 0.7 - sprite_h * 0.06)
            tip_x = int(knee_x + side * math.cos(angle + 0.5) * seg2_len)
            tip_y = int(ceph_cy + sprite_h * 0.18 + int(abs(leg_anim) * sprite_h * 0.08))

            pygame.draw.line(screen, leg_color, (ceph_cx, ceph_cy), (knee_x, knee_y), leg_thickness)
            pygame.draw.line(screen, leg_color, (knee_x, knee_y), (tip_x, tip_y), leg_thickness)

    if ceph_r > 4:
        eye_color = WHITE if hit else shade_color((220, 20, 20), shade)
        eye_size = max(ceph_r // 5, 1)
        for ox, oy in [(-2, -2), (2, -2), (-4, 0), (4, 0)]:
            ex = ceph_cx + ox * eye_size
            ey = ceph_cy - ceph_r // 3 + oy * eye_size // 2
            pygame.draw.circle(screen, eye_color, (ex, ey), eye_size)

    if ceph_r > 5:
        fang_color = WHITE if hit else shade_color((180, 160, 130), shade)
        fang_len = ceph_r * 2 // 3
        fang_y_base = ceph_cy + ceph_r // 2
        fang_spread = 2 + int(attack_phase * 3)
        pygame.draw.line(
            screen,
            fang_color,
            (ceph_cx - fang_spread, fang_y_base),
            (ceph_cx - fang_spread - 1, fang_y_base + fang_len),
            max(leg_thickness, 2),
        )
        pygame.draw.line(
            screen,
            fang_color,
            (ceph_cx + fang_spread, fang_y_base),
            (ceph_cx + fang_spread + 1, fang_y_base + fang_len),
            max(leg_thickness, 2),
        )

    if e.hp < e.max_hp:
        bar_w = sprite_w
        bar_h = max(3, sprite_h // 20)
        bar_y = ceph_cy - ceph_r - bar_h - 4
        bar_x = screen_x - bar_w // 2
        pygame.draw.rect(screen, (60, 0, 0), (bar_x, bar_y, bar_w, bar_h))
        fill_w = int(bar_w * e.hp / e.max_hp)
        pygame.draw.rect(screen, (220, 30, 30), (bar_x, bar_y, fill_w, bar_h))


def _draw_humanoid(
    screen: pygame.Surface,
    e: Enemy,
    screen_x: int,
    screen_y: int,
    sprite_h: int,
    sprite_w: int,
    shade: float,
    hit: bool,
    walk_cycle: float,
    bob_offset: int,
    attack_phase: float,
) -> None:
    """Draw a humanoid enemy sprite (regular, scout, or boss)."""
    is_boss = isinstance(e, Boss)

    leg_top = screen_y + sprite_h * 3 // 4 - bob_offset
    leg_h = sprite_h // 4
    leg_w = max(sprite_w // 5, 2)
    leg_gap = sprite_w // 4
    leg_color = (40, 40, 40) if not hit else WHITE
    left_leg_offset = int(walk_cycle * sprite_w * 0.2)
    right_leg_offset = -left_leg_offset
    pygame.draw.rect(
        screen,
        leg_color,
        (screen_x - leg_gap - leg_w // 2 + left_leg_offset, leg_top, leg_w, leg_h),
    )
    pygame.draw.rect(
        screen,
        leg_color,
        (screen_x + leg_gap - leg_w // 2 + right_leg_offset, leg_top, leg_w, leg_h),
    )
    boot_h = max(leg_h // 4, 2)
    boot_color = (30, 30, 30) if not hit else WHITE
    pygame.draw.rect(
        screen,
        boot_color,
        (screen_x - leg_gap - leg_w + left_leg_offset, leg_top + leg_h - boot_h, leg_w * 2, boot_h),
    )
    pygame.draw.rect(
        screen,
        boot_color,
        (
            screen_x + leg_gap - leg_w + right_leg_offset,
            leg_top + leg_h - boot_h,
            leg_w * 2,
            boot_h,
        ),
    )

    torso_top = screen_y + sprite_h * 2 // 7 - bob_offset
    torso_h = sprite_h * 3 // 7
    torso_w = sprite_w
    base = WHITE if hit else e.body_color
    pygame.draw.rect(
        screen, shade_color(base, shade), (screen_x - torso_w // 2, torso_top, torso_w, torso_h)
    )
    highlight_w = max(torso_w // 5, 2)
    pygame.draw.rect(
        screen,
        shade_color(base, shade, 1.4),
        (screen_x - torso_w // 2, torso_top, highlight_w, torso_h),
    )
    pygame.draw.rect(
        screen,
        shade_color(base, shade, 0.5),
        (screen_x + torso_w // 2 - highlight_w, torso_top, highlight_w, torso_h),
    )
    belt_y = torso_top + torso_h - max(torso_h // 8, 2)
    pygame.draw.rect(
        screen,
        (50, 30, 20) if not hit else WHITE,
        (screen_x - torso_w // 2, belt_y, torso_w, max(torso_h // 8, 2)),
    )

    arm_w = max(torso_w // 5, 2)
    arm_h = torso_h * 3 // 4
    arm_top = torso_top + torso_h // 8
    arm_color = WHITE if hit else shade_color(e.arm_color, shade)
    left_arm_swing = int(-walk_cycle * sprite_h * 0.08)
    right_arm_swing = int(walk_cycle * sprite_h * 0.08)
    right_arm_raise = int(attack_phase * arm_h * 0.6)
    pygame.draw.rect(
        screen, arm_color, (screen_x - torso_w // 2 - arm_w, arm_top + left_arm_swing, arm_w, arm_h)
    )
    pygame.draw.rect(
        screen,
        arm_color,
        (screen_x + torso_w // 2, arm_top + right_arm_swing - right_arm_raise, arm_w, arm_h),
    )
    hand_r = max(arm_w * 2 // 3, 2)
    hand_color = WHITE if hit else shade_color((200, 160, 120), shade)
    pygame.draw.circle(
        screen,
        hand_color,
        (screen_x - torso_w // 2 - arm_w // 2, arm_top + arm_h + left_arm_swing),
        hand_r,
    )
    pygame.draw.circle(
        screen,
        hand_color,
        (screen_x + torso_w // 2 + arm_w // 2, arm_top + arm_h + right_arm_swing - right_arm_raise),
        hand_r,
    )

    neck_w = max(torso_w // 5, 2)
    neck_h = max(sprite_h // 16, 2)
    neck_color = WHITE if hit else shade_color((200, 160, 120), shade)
    pygame.draw.rect(
        screen, neck_color, (screen_x - neck_w // 2, torso_top - neck_h, neck_w, neck_h)
    )

    head_r = max(sprite_w // 3, 4)
    head_cy = torso_top - neck_h - head_r
    skin_r, skin_g, skin_b = WHITE if hit else shade_color((210, 170, 130), shade)
    pygame.draw.circle(screen, (skin_r, skin_g, skin_b), (screen_x, head_cy), head_r)
    if head_r > 6:
        hl_r = head_r // 3
        hl_x = screen_x - head_r // 4
        hl_y = head_cy - head_r // 4
        hl_color = (min(255, skin_r + 40), min(255, skin_g + 40), min(255, skin_b + 40))
        pygame.draw.circle(screen, hl_color, (hl_x, hl_y), hl_r)
        sh_r = head_r // 3
        sh_x = screen_x + head_r // 4
        sh_y = head_cy + head_r // 4
        sh_color = (max(0, skin_r - 50), max(0, skin_g - 50), max(0, skin_b - 50))
        pygame.draw.circle(screen, sh_color, (sh_x, sh_y), sh_r)

    if head_r > 5:
        eye_off = head_r // 3
        eye_r_size = max(head_r // 4, 2)
        pygame.draw.circle(
            screen, (240, 240, 240), (screen_x - eye_off, head_cy - head_r // 6), eye_r_size
        )
        pygame.draw.circle(
            screen, (240, 240, 240), (screen_x + eye_off, head_cy - head_r // 6), eye_r_size
        )
        pupil_r = max(eye_r_size // 2, 1)
        pygame.draw.circle(
            screen, (20, 20, 20), (screen_x - eye_off, head_cy - head_r // 6), pupil_r
        )
        pygame.draw.circle(
            screen, (20, 20, 20), (screen_x + eye_off, head_cy - head_r // 6), pupil_r
        )
        brow_y = head_cy - head_r // 6 - eye_r_size - 1
        brow_w = eye_r_size + 2
        pygame.draw.line(
            screen,
            (40, 20, 20),
            (screen_x - eye_off - brow_w // 2, brow_y - 2),
            (screen_x - eye_off + brow_w // 2, brow_y + 1),
            2,
        )
        pygame.draw.line(
            screen,
            (40, 20, 20),
            (screen_x + eye_off - brow_w // 2, brow_y + 1),
            (screen_x + eye_off + brow_w // 2, brow_y - 2),
            2,
        )

    if head_r > 6:
        mouth_y = head_cy + head_r // 3
        mouth_w = head_r // 2
        pygame.draw.arc(
            screen,
            (60, 20, 20),
            (screen_x - mouth_w, mouth_y - mouth_w // 3, mouth_w * 2, mouth_w),
            math.pi,
            2 * math.pi,
            2,
        )

    if is_boss and head_r > 5:
        horn_color = (180, 160, 60) if not hit else WHITE
        horn_h = head_r
        pygame.draw.polygon(
            screen,
            horn_color,
            [
                (screen_x - head_r + 2, head_cy - head_r // 2),
                (screen_x - head_r - horn_h // 2, head_cy - head_r - horn_h),
                (screen_x - head_r // 2, head_cy - head_r + 2),
            ],
        )
        pygame.draw.polygon(
            screen,
            horn_color,
            [
                (screen_x + head_r - 2, head_cy - head_r // 2),
                (screen_x + head_r + horn_h // 2, head_cy - head_r - horn_h),
                (screen_x + head_r // 2, head_cy - head_r + 2),
            ],
        )

    if e.hp < e.max_hp:
        bar_w = sprite_w if not is_boss else int(sprite_w * 1.5)
        bar_h = max(3, sprite_h // 20)
        bar_y = head_cy - head_r - bar_h - 4
        if is_boss:
            bar_y -= head_r
        bar_x = screen_x - bar_w // 2
        pygame.draw.rect(screen, (60, 0, 0), (bar_x, bar_y, bar_w, bar_h))
        fill_w = int(bar_w * e.hp / e.max_hp)
        pygame.draw.rect(screen, (220, 30, 30), (bar_x, bar_y, fill_w, bar_h))
        if is_boss and bar_w > 20:
            pygame.draw.rect(screen, (60, 0, 60), (bar_x, bar_y - bar_h - 2, bar_w, bar_h))
