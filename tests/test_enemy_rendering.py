"""Enemy sprites must show wounds, hits, walking, and attacks."""

import math

import numpy as np
import pygame
import pytest

from shooter.entities import Boss, Enemy, Scout, Spider
from shooter.occlusion import DepthBuffer
from shooter.render_sprites import Camera, draw_enemy
from tests.support import make_screen

HEALTH_COLOR = (220, 30, 30)
LOST_HEALTH_COLOR = (60, 0, 0)

every_enemy_type = pytest.mark.parametrize(
    "enemy_type", (Enemy, Scout, Spider, Boss), ids=("enemy", "scout", "spider", "boss")
)


def render(enemy: Enemy) -> np.typing.NDArray[np.uint8]:
    screen = make_screen()
    draw_enemy(screen, enemy, Camera(2.5, 5.5, 0.0), DepthBuffer())
    return pygame.surfarray.array3d(screen)


@every_enemy_type
def test_a_bar_shows_the_health_a_wounded_enemy_has_left(enemy_type: type[Enemy]) -> None:
    enemy = enemy_type(4.5, 5.5)

    def bar_pixels(color: tuple[int, int, int]) -> int:
        return int((render(enemy) == color).all(axis=2).sum())

    assert bar_pixels(HEALTH_COLOR) == bar_pixels(LOST_HEALTH_COLOR) == 0
    for hp in (enemy.max_hp - 1, enemy.max_hp // 2, 1):
        enemy.hp = hp
        left, lost = bar_pixels(HEALTH_COLOR), bar_pixels(LOST_HEALTH_COLOR)
        assert left / (left + lost) == pytest.approx(hp / enemy.max_hp, abs=0.02)


@every_enemy_type
def test_enemies_animate_walking_attacking_and_getting_hit(enemy_type: type[Enemy]) -> None:
    def look(
        time: float, *, moving: bool = False, attacking: bool = False, damage_timer: int = 0
    ) -> bytes:
        enemy = enemy_type(4.5, 5.5)
        enemy.anim_time = time
        enemy.moving, enemy.attacking, enemy.damage_timer = moving, attacking, damage_timer
        return render(enemy).tobytes()

    # Half a stride apart the body is at the same height, so only the limbs can differ.
    assert look(0.2, moving=True) != look(0.2 + math.pi / 6, moving=True)
    strike, recover = math.pi / 16, 3 * math.pi / 16
    assert look(strike, attacking=True) != look(recover, attacking=True)
    assert look(strike, attacking=True) != look(strike)
    assert look(0.2, damage_timer=150) != look(0.2)
