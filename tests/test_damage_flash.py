"""Taking damage must be visible even when the attacker is out of view."""

import numpy as np
import pygame
import pygame.freetype

from shooter.combat import update_enemies
from shooter.constants import DAMAGE_COOLDOWN_MS, HEIGHT, PLAYER_MAX_HP, WIDTH
from shooter.entities import Enemy
from shooter.occlusion import DepthBuffer
from shooter.render_game import draw_frame
from shooter.state import GameState
from shooter.textures import generate_textures
from shooter.types import Sfx


def test_a_hit_from_behind_reddens_the_view_until_the_immunity_ends(
    state: GameState,
    sfx: Sfx,
    screen: pygame.Surface,
    font: pygame.freetype.Font,
    depth: DepthBuffer,
) -> None:
    textures = generate_textures()
    # Leave out the HUD, minimap, and weapon.
    view = screen.subsurface((0, 0, WIDTH // 2, HEIGHT // 2))

    def draw() -> np.typing.NDArray[np.uint8]:
        draw_frame(state, screen, font, textures, depth, False)
        return pygame.surfarray.array3d(view)

    state.px, state.py = 5.5, 5.5
    calm = draw()
    state.enemies = [Enemy(4.9, 5.5)]
    update_enemies(state, 16, sfx)
    assert state.hp < PLAYER_MAX_HP
    state.enemies.clear()
    hurt = draw()
    update_enemies(state, DAMAGE_COOLDOWN_MS // 2, sfx)
    fading = draw()

    assert hurt[..., 0].mean() > fading[..., 0].mean() + 20 > calm[..., 0].mean() + 40
    np.testing.assert_array_equal(hurt[..., 1:], calm[..., 1:])
    # A long frame can leave the cooldown below zero.
    update_enemies(state, DAMAGE_COOLDOWN_MS, sfx)
    assert state.damage_cooldown < 0
    np.testing.assert_array_equal(draw(), calm)
