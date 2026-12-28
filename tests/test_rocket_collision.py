"""Projectile contact must agree with walls and splash visibility at every step."""

import math

import pygame
import pytest

from shooter.combat import update_rockets
from shooter.constants import DOOR_RETRY_DELAY, EXPLOSION_DURATION, PLAYER_MAX_HP, WEAPONS, Weapon
from shooter.entities import Boss, Enemy, Rocket
from shooter.map import BARRIER_TILE, DOOR_TILE, EXIT_TILE, FLOOR_TILE, WALL_TILE
from shooter.simulation import update_doors, update_game
from shooter.state import GameState
from shooter.types import DoorAnim, Sfx
from tests.support import Keys, SoundMocks, send_events


@pytest.mark.parametrize("reverse", (False, True), ids=("forward", "reverse"))
@pytest.mark.parametrize(
    "start, end",
    (
        ((2.9, 3.2), (3.2, 2.9)),
        ((3.8, 2.9), (4.1, 3.2)),
        ((4.1, 3.8), (3.8, 4.1)),
        ((3.2, 4.1), (2.9, 3.8)),
        ((2.9, 3.1), (3.1, 2.9)),
    ),
    ids=("northwest", "northeast", "southeast", "southwest", "exact-corner"),
)
@pytest.mark.parametrize("tile", (1, DOOR_TILE), ids=("wall", "door"))
def test_corners_stop_rockets_even_when_both_endpoints_are_clear(
    reverse: bool,
    start: tuple[float, float],
    end: tuple[float, float],
    tile: int,
    sfx: Sfx,
    state: GameState,
) -> None:
    state.world.maze[3][3] = tile
    source, target = (end, start) if reverse else (start, end)
    rocket = Rocket(*source, math.atan2(target[1] - source[1], target[0] - source[0]))
    state.rockets = [rocket]
    update_rockets(state, 50, sfx)
    assert rocket.exploded
    assert not state.world.blocks_sight(rocket.x, rocket.y)
    assert state.world.has_line_of_sight(*source, rocket.x, rocket.y)


@pytest.mark.parametrize("dt", (8, 16, 50))
def test_wall_contact_is_independent_of_frame_size(dt: int, sfx: Sfx, state: GameState) -> None:
    state.world.maze[5][5] = 1
    rocket = Rocket(2.9, 5.5, 0.0)
    state.rockets = [rocket]
    for _ in range(100):
        update_rockets(state, dt, sfx)
        if rocket.exploded:
            break
    assert rocket.exploded
    assert rocket.x == pytest.approx(5.0, rel=0, abs=5e-6)
    assert rocket.x < 5.0


def test_rocket_strikes_the_visible_face_of_a_locked_exit(state: GameState, sfx: Sfx) -> None:
    state.world.exit_pos = (19, 13)
    state.world.maze[13][19] = EXIT_TILE
    state.px, state.py = 18.5, 13.5
    rocket = Rocket(state.px, state.py, 0)
    state.rockets = [rocket]
    update_rockets(state, 50, sfx)
    assert not rocket.exploded
    update_rockets(state, 50, sfx)
    assert rocket.exploded
    assert 18.99999 < rocket.x < 19
    assert state.hp < PLAYER_MAX_HP


def test_door_waits_for_a_flying_rocket_but_not_its_explosion(state: GameState, sfx: Sfx) -> None:
    state.px, state.py = 3.5, 5.5
    state.door_anim[5, 5] = DoorAnim(phase="open", progress=1.0, timer=16)
    rocket = Rocket(5.5, 5.5, 0.0)
    target = Enemy(6.5, 5.5)
    state.rockets = [rocket]
    state.enemies = [target]

    update_game(state, 16, Keys(), set(), sfx)
    assert state.world.tile_at(5, 5) == FLOOR_TILE
    assert state.door_anim[5, 5]["timer"] == DOOR_RETRY_DELAY
    assert not rocket.exploded
    for _ in range(3):
        update_game(state, 16, Keys(), set(), sfx)
    assert rocket.exploded and int(rocket.x) == 5
    assert not target.alive

    update_doors(state, DOOR_RETRY_DELAY, sfx)
    assert state.world.tile_at(5, 5) == DOOR_TILE


def test_muzzle_hits_close_wall_and_applies_self_damage_on_clear_side(
    sfx: Sfx, sounds: SoundMocks, state: GameState
) -> None:
    state.world.maze[5][5] = 1
    state.px, state.py = 4.79, 5.5
    state.weapon = Weapon.ROCKETS
    state.owned[Weapon.ROCKETS] = True
    state.ammo[WEAPONS[Weapon.ROCKETS].ammo_pool] = 1
    send_events(state, sfx, set(), pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1))
    rocket = state.rockets[0]
    assert rocket.exploded
    assert rocket.x < 5
    assert not state.world.blocks_sight(rocket.x, rocket.y)
    assert state.hp < 100
    hp = state.hp
    update_rockets(state, 16, sfx)
    assert state.hp == hp
    sounds["explosion"].play.assert_called_once()


@pytest.mark.parametrize("angle, hits", ((0.0, False), (math.pi, True)), ids=("behind", "ahead"))
def test_point_blank_rockets_only_hit_enemies_in_front_of_the_player(
    angle: float, hits: bool, sfx: Sfx, state: GameState
) -> None:
    state.px, state.py, state.pa = 5.5, 5.5, angle
    state.weapon = Weapon.ROCKETS
    state.owned[Weapon.ROCKETS] = True
    state.ammo[WEAPONS[Weapon.ROCKETS].ammo_pool] = 1
    # Within contact range both at launch and when the rocket leaves the muzzle.
    enemy = Enemy(5.4, 5.5)
    state.enemies = [enemy]
    send_events(state, sfx, set(), pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1))
    update_rockets(state, 16, sfx)
    assert state.rockets[0].exploded == hits
    assert enemy.alive != hits
    assert (state.hp < PLAYER_MAX_HP) == hits


@pytest.mark.parametrize(
    "tile, source",
    ((1, (2.8, 3.1)), (BARRIER_TILE, (2.9, 3.2))),
    ids=("wall-miss", "barrier-crossing"),
)
def test_near_corner_miss_and_barriers_remain_clear(
    tile: int, source: tuple[float, float], sfx: Sfx, state: GameState
) -> None:
    state.world.maze[3][3] = tile
    rocket = Rocket(*source, -math.pi / 4)
    state.rockets = [rocket]
    update_rockets(state, 50, sfx)
    assert not rocket.exploded


@pytest.mark.parametrize("tile", (WALL_TILE, DOOR_TILE), ids=("wall", "door"))
@pytest.mark.parametrize("dt", (16, 50, 250))
def test_rocket_waits_for_a_clear_blast_path_around_a_corner(
    tile: int, dt: int, sfx: Sfx, state: GameState
) -> None:
    state.world.maze[4][4] = tile
    state.px, state.py = 3.5, 3.75
    enemy = Enemy(5.05, 4.1)
    state.enemies = [enemy]
    rocket = Rocket(3.9, 3.75, 0)
    state.rockets = [rocket]
    # The radius starts at x=4.56, but the corner at (5, 4) shields the enemy
    # until x=4.875. A long frame can cross the entire contact circle.
    for _ in range(10):
        update_rockets(state, dt, sfx)
        if rocket.exploded:
            break
        assert state.hp == PLAYER_MAX_HP
    assert rocket.exploded
    assert rocket.x == pytest.approx(4.875, abs=1e-6)
    assert not enemy.alive


def test_enemy_contacts_are_swept_and_nearest_contact_wins(sfx: Sfx, state: GameState) -> None:
    near = Enemy(5.0, 5.5)
    far = Enemy(8.0, 5.5)
    state.enemies = [far, near]
    rocket = Rocket(2.9, 5.5, 0.0)
    state.rockets = [rocket]
    update_rockets(state, 1000, sfx)
    assert rocket.exploded
    assert rocket.x == pytest.approx(4.4, rel=0, abs=5e-8)
    assert not near.alive
    assert far.hp == far.max_hp
    assert state.kills == 1


@pytest.mark.parametrize("final_step", (1, 50), ids=("exact-expiry", "past-expiry"))
def test_explosions_expire_without_repeating_damage_or_removing_live_rockets(
    final_step: int, sounds: SoundMocks, state: GameState
) -> None:
    state.px, state.py = 4.5, 5.5
    target = Boss(5.5, 5.5)
    state.enemies = [target]
    rocket = Rocket(state.px, state.py, 0.0)
    flying = Rocket(2.5, 10.5, 0.0)
    state.rockets = [rocket, flying]

    update_rockets(state, 100, sounds.sfx)
    assert rocket.exploded
    assert rocket.alive
    assert rocket.explosion_timer == EXPLOSION_DURATION
    assert 0 < target.hp < target.max_hp
    assert 0 < state.hp < PLAYER_MAX_HP
    hp, target_hp = state.hp, target.hp
    impact = rocket.x, rocket.y
    # Damage immunity must not hide a repeated explosion.
    state.damage_cooldown = 0

    update_rockets(state, EXPLOSION_DURATION - 1, sounds.sfx)
    assert rocket.alive
    assert rocket.explosion_timer == 1
    assert state.rockets == [rocket, flying]
    assert (rocket.x, rocket.y) == impact
    assert (state.hp, target.hp) == (hp, target_hp)
    flying_x = flying.x

    update_rockets(state, final_step, sounds.sfx)
    assert not rocket.alive
    assert state.rockets == [flying]
    assert flying.alive and not flying.exploded
    assert flying.x > flying_x

    update_rockets(state, 16, sounds.sfx)
    assert (state.hp, target.hp) == (hp, target_hp)
    assert state.kills == 0
    sounds["explosion"].play.assert_called_once()
    sounds["enemy_hurt"].play.assert_called_once()
