"""Weapon definitions drive firing, shared ammo, pickups, and kill accounting."""

from unittest.mock import patch

import pygame
import pytest

from shooter.combat import update_combat
from shooter.constants import (
    EMPTY_CLICK_DELAY,
    MAX_AMMO,
    PISTOL_DAMAGE,
    SHOTGUN_PELLETS,
    SHOTGUN_RANGE,
    WEAPONS,
    Weapon,
)
from shooter.entities import PICKUP_WEAPONS, Boss, Enemy, WeaponPickup
from shooter.simulation import update_pickups
from shooter.state import GameState
from tests.support import SoundMocks, send_events, weapon_name


@pytest.fixture
def state(state: GameState) -> GameState:
    state.px, state.py = 2.5, 5.5
    return state


def fire(sounds: SoundMocks, state: GameState) -> None:
    send_events(state, sounds.sfx, set(), pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1))


def key_event(event_type: int, scancode: int) -> pygame.event.Event:
    return pygame.event.Event(event_type, key=pygame.K_UNKNOWN, scancode=scancode)


@pytest.mark.parametrize("weapon_id", tuple(Weapon), ids=weapon_name)
def test_unowned_and_empty_weapons_cannot_deal_damage(
    weapon_id: Weapon, sounds: SoundMocks, state: GameState
) -> None:
    target = Enemy(3.5, 5.5)
    state.enemies = [target]
    state.weapon = weapon_id
    state.owned[weapon_id] = False
    state.shoot_timer = 0
    state.ammo = [3, 3, 3, 3]
    fire(sounds, state)
    assert state.ammo == [3, 3, 3, 3]
    state.owned[weapon_id] = True
    state.ammo = [0, 0, 0, 0]
    fire(sounds, state)
    assert state.ammo == [0, 0, 0, 0]
    assert target.hp == target.max_hp
    assert state.kills == 0
    assert state.rockets == []


def test_pistol_deals_damage_and_counts_a_kill_once(sounds: SoundMocks, state: GameState) -> None:
    target = Enemy(state.px + 1, state.py)
    state.enemies = [target]
    fire(sounds, state)
    assert target.hp == target.max_hp - PISTOL_DAMAGE
    assert target.alive
    assert state.kills == 0
    sounds["enemy_hurt"].play.assert_called_once()
    sounds["enemy_die"].play.assert_not_called()

    fire(sounds, state)
    assert target.hp == target.max_hp - PISTOL_DAMAGE
    sounds["enemy_hurt"].play.assert_called_once()

    update_combat(state, WEAPONS[Weapon.PISTOL].fire_interval_ms, sounds.sfx)
    fire(sounds, state)
    assert target.hp == 0
    assert not target.alive
    assert state.kills == 1
    sounds["enemy_die"].play.assert_called_once()

    update_combat(state, WEAPONS[Weapon.PISTOL].fire_interval_ms, sounds.sfx)
    fire(sounds, state)
    assert state.kills == 1
    sounds["enemy_die"].play.assert_called_once()


def test_pistol_and_gatling_share_ammo_when_switching(sounds: SoundMocks, state: GameState) -> None:
    state.ammo[0] = 10
    fire(sounds, state)
    state.owned[Weapon.GATLING] = True
    switch = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_3, scancode=pygame.KSCAN_3)
    send_events(state, sounds.sfx, set(), switch)
    fire(sounds, state)
    assert state.ammo[0] == 8


def test_number_row_switches_weapons_on_any_keyboard_layout(
    sounds: SoundMocks, state: GameState
) -> None:
    # On AZERTY the unshifted "2" key reports "é" instead of K_2.
    state.owned[Weapon.SHOTGUN] = True
    switch = pygame.event.Event(pygame.KEYDOWN, key=ord("é"), scancode=pygame.KSCAN_2)
    send_events(state, sounds.sfx, set(), switch)
    assert state.weapon == Weapon.SHOTGUN


@pytest.mark.parametrize(
    ("scancode", "expected"),
    (
        (pygame.KSCAN_C, (Weapon.GATLING, Weapon.NUKE, Weapon.PISTOL)),
        (pygame.KSCAN_Z, (Weapon.NUKE, Weapon.GATLING, Weapon.PISTOL)),
    ),
    ids=("next", "previous"),
)
def test_cycle_keys_step_through_owned_weapons_and_wrap(
    scancode: int, expected: tuple[Weapon, ...], sounds: SoundMocks, state: GameState
) -> None:
    state.owned[Weapon.GATLING] = True
    for weapon in expected:
        # The keycode varies by layout; only the physical key matters.
        send_events(state, sounds.sfx, set(), key_event(pygame.KEYDOWN, scancode))
        assert state.weapon == weapon


def test_fire_key_shoots_once_per_press(sounds: SoundMocks, state: GameState) -> None:
    ammo = state.ammo[0]
    send_events(state, sounds.sfx, set(), key_event(pygame.KEYDOWN, pygame.KSCAN_X))
    update_combat(state, 1000, sounds.sfx)
    assert state.ammo[0] == ammo - 1
    sounds["pistol"].play.assert_called_once()


@pytest.mark.parametrize("keyboard", (True, False), ids=("key", "mouse"))
def test_quick_gatling_tap_fires_once_even_with_both_events_in_one_frame(
    keyboard: bool, sounds: SoundMocks, state: GameState
) -> None:
    state.owned[Weapon.GATLING] = True
    state.switch_weapon(Weapon.GATLING)
    ammo = state.ammo[0]
    if keyboard:
        down = key_event(pygame.KEYDOWN, pygame.KSCAN_X)
        up = key_event(pygame.KEYUP, pygame.KSCAN_X)
    else:
        down = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1)
        up = pygame.event.Event(pygame.MOUSEBUTTONUP, button=1)
    send_events(state, sounds.sfx, set(), down, up)
    assert not state.fire_held
    assert state.ammo[0] == ammo - 1
    update_combat(state, 16, sounds.sfx)
    send_events(state, sounds.sfx, set(), down, up)
    update_combat(state, 100, sounds.sfx)
    assert state.ammo[0] == ammo - 1
    sounds["gatling"].play.assert_called_once()


def test_gatling_fires_until_both_fire_inputs_are_released(
    sounds: SoundMocks, state: GameState
) -> None:
    state.owned[Weapon.GATLING] = True
    state.switch_weapon(Weapon.GATLING)
    interval = WEAPONS[Weapon.GATLING].fire_interval_ms
    ammo = state.ammo[0]

    send_events(state, sounds.sfx, set(), key_event(pygame.KEYDOWN, pygame.KSCAN_X))
    update_combat(state, 0, sounds.sfx)
    assert state.ammo[0] == ammo - 1

    mouse_down = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1)
    mouse_up = pygame.event.Event(pygame.MOUSEBUTTONUP, button=1)
    send_events(state, sounds.sfx, set(), mouse_down, mouse_up)
    update_combat(state, interval, sounds.sfx)
    assert state.ammo[0] == ammo - 2

    send_events(state, sounds.sfx, set(), mouse_down, key_event(pygame.KEYUP, pygame.KSCAN_X))
    update_combat(state, interval, sounds.sfx)
    assert state.ammo[0] == ammo - 3

    send_events(state, sounds.sfx, set(), mouse_up)
    update_combat(state, interval, sounds.sfx)
    assert state.ammo[0] == ammo - 3


@pytest.mark.parametrize("status", ("paused", "game_over"))
def test_weapon_action_keys_do_nothing_outside_gameplay(
    status: str, sounds: SoundMocks, state: GameState
) -> None:
    setattr(state, status, True)
    ammo = state.ammo.copy()
    for scancode in (pygame.KSCAN_X, pygame.KSCAN_Z):
        send_events(state, sounds.sfx, set(), key_event(pygame.KEYDOWN, scancode))
    assert state.weapon == Weapon.PISTOL
    assert state.ammo == ammo
    assert not state.fire_held


@pytest.mark.parametrize("weapon_id", tuple(Weapon), ids=weapon_name)
def test_switching_away_and_back_cannot_bypass_any_weapon_cooldown(
    weapon_id: Weapon, sounds: SoundMocks, state: GameState
) -> None:
    weapon = WEAPONS[weapon_id]
    state.owned = [True] * len(WEAPONS)
    state.ammo = [10, 10, 10, 10]
    state.switch_weapon(weapon_id)
    fire(sounds, state)
    ammo = state.ammo.copy()
    other = Weapon.NUKE if weapon_id != Weapon.NUKE else Weapon.PISTOL
    state.switch_weapon(other)
    update_combat(state, weapon.fire_interval_ms - 1, sounds.sfx)
    state.switch_weapon(weapon_id)
    fire(sounds, state)
    assert state.ammo == ammo
    update_combat(state, 1, sounds.sfx)
    fire(sounds, state)
    ammo[weapon.ammo_pool] -= 1
    assert state.ammo == ammo


def test_empty_click_cooldown_survives_switching(sounds: SoundMocks, state: GameState) -> None:
    state.ammo[0] = 0
    fire(sounds, state)
    state.switch_weapon(Weapon.NUKE)
    state.switch_weapon(Weapon.PISTOL)
    fire(sounds, state)
    sounds["empty"].play.assert_called_once()
    update_combat(state, EMPTY_CLICK_DELAY, sounds.sfx)
    fire(sounds, state)
    assert sounds["empty"].play.call_count == 2


@pytest.mark.parametrize(
    "schedule",
    (*((dt,) * (6000 // dt) for dt in (10, 16, 20, 30, 40, 50, 250)), (17, 43, 31, 9) * 60),
    ids=("10ms", "16ms", "20ms", "30ms", "40ms", "50ms", "250ms", "irregular"),
)
def test_gatling_fire_rate_is_independent_of_frame_intervals(
    schedule: tuple[int, ...], sounds: SoundMocks, state: GameState
) -> None:
    state.owned[Weapon.GATLING] = True
    state.switch_weapon(Weapon.GATLING)
    state.ammo[0] = 999
    target = Enemy(state.px + 1, state.py)
    target.hp = 1000
    state.enemies = [target]
    fire(sounds, state)  # First shot at time zero, then six seconds of held fire.
    for dt in schedule:
        update_combat(state, dt, sounds.sfx)
    assert state.ammo[0] == 999 - 101
    assert target.hp == 1000 - 101


def test_idle_gatling_does_not_accumulate_catch_up_shots(
    sounds: SoundMocks, state: GameState
) -> None:
    state.owned[Weapon.GATLING] = True
    state.switch_weapon(Weapon.GATLING)
    fire(sounds, state)
    assert state.mouse_held
    ammo = state.ammo[0]
    update_combat(state, WEAPONS[Weapon.GATLING].fire_interval_ms, sounds.sfx)
    assert state.ammo[0] == ammo - 1
    assert sounds["gatling"].play.call_count == 2

    release = pygame.event.Event(pygame.MOUSEBUTTONUP, button=1)
    assert send_events(state, sounds.sfx, set(), release)
    assert not state.mouse_held
    ammo = state.ammo[0]
    update_combat(state, 6000, sounds.sfx)
    assert state.ammo[0] == ammo
    assert sounds["gatling"].play.call_count == 2
    fire(sounds, state)
    assert state.ammo[0] == ammo - 1
    assert state.shoot_timer == WEAPONS[Weapon.GATLING].fire_interval_ms


def test_gatling_catch_up_stops_when_ammo_runs_out(sounds: SoundMocks, state: GameState) -> None:
    state.owned[Weapon.GATLING] = True
    state.switch_weapon(Weapon.GATLING)
    state.ammo[0] = 3
    fire(sounds, state)
    update_combat(state, 250, sounds.sfx)
    assert state.ammo[0] == 0
    assert sounds["gatling"].play.call_count == 3
    sounds["empty"].play.assert_called_once()


def test_gatling_pickup_unlocks_weapon_and_caps_shared_ammo(
    sounds: SoundMocks, state: GameState
) -> None:
    state.ammo[0] = MAX_AMMO[0] - 1
    pickup = WeaponPickup(state.px, state.py, Weapon.GATLING)
    state.weapon_pickups = [pickup]
    update_pickups(state, 16, sounds.sfx)
    assert state.owned[Weapon.GATLING]
    assert state.weapon == Weapon.GATLING
    assert state.ammo[0] == MAX_AMMO[0]
    assert not pickup.active


@pytest.mark.parametrize("ammo_level", ("empty", "near-cap"))
@pytest.mark.parametrize("weapon_id", PICKUP_WEAPONS, ids=weapon_name)
def test_owned_weapon_pickups_refill_only_their_ammo_pool(
    ammo_level: str, weapon_id: Weapon, sounds: SoundMocks, state: GameState
) -> None:
    weapon = WEAPONS[weapon_id]
    pool = weapon.ammo_pool
    initial, expected = {
        "empty": (0, weapon.pickup_ammo),
        "near-cap": (MAX_AMMO[pool] - 1, MAX_AMMO[pool]),
    }[ammo_level]
    equipped = Weapon.SHOTGUN if weapon_id == Weapon.PISTOL else Weapon.PISTOL
    state.weapon = equipped
    state.owned[equipped] = True
    state.owned[weapon_id] = True
    owned = state.owned.copy()
    state.ammo[pool] = initial
    expected_ammo = state.ammo.copy()
    expected_ammo[pool] = expected
    pickup = WeaponPickup(state.px, state.py, weapon_id)
    state.weapon_pickups = [pickup]

    update_pickups(state, 16, sounds.sfx)

    assert state.ammo == expected_ammo
    assert state.owned == owned
    assert state.weapon == equipped
    assert not pickup.active
    sounds["pickup"].play.assert_called_once()

    update_pickups(state, 16, sounds.sfx)
    assert state.ammo == expected_ammo
    sounds["pickup"].play.assert_called_once()


@pytest.mark.parametrize("weapon_id", PICKUP_WEAPONS, ids=weapon_name)
def test_owned_weapon_pickups_remain_available_when_ammo_is_full(
    weapon_id: Weapon, sounds: SoundMocks, state: GameState
) -> None:
    pool = WEAPONS[weapon_id].ammo_pool
    equipped = Weapon.SHOTGUN if weapon_id == Weapon.PISTOL else Weapon.PISTOL
    state.weapon = equipped
    state.owned[equipped] = True
    state.owned[weapon_id] = True
    owned = state.owned.copy()
    state.ammo[pool] = MAX_AMMO[pool]
    ammo = state.ammo.copy()
    pickup = WeaponPickup(state.px, state.py, weapon_id)
    state.weapon_pickups = [pickup]

    update_pickups(state, 16, sounds.sfx)

    assert state.ammo == ammo
    assert state.owned == owned
    assert state.weapon == equipped
    assert pickup.active
    sounds["pickup"].play.assert_not_called()


def test_shotgun_counts_a_kill_once_despite_multiple_pellets(
    sounds: SoundMocks, state: GameState
) -> None:
    target = Enemy(3.5, 5.5)
    state.enemies = [target]
    state.weapon = Weapon.SHOTGUN
    state.owned[Weapon.SHOTGUN] = True
    state.ammo[1] = 3
    fire(sounds, state)
    assert not target.alive
    assert state.kills == 1
    sounds["enemy_die"].play.assert_called_once()


@pytest.mark.parametrize("offset, hits", ((-0.01, True), (0.01, False)), ids=("inside", "outside"))
def test_shotgun_range_ends_at_the_first_contact_with_the_target(
    offset: float, hits: bool, sounds: SoundMocks, state: GameState
) -> None:
    target = Boss(state.px + SHOTGUN_RANGE + Boss.hit_radius + offset, state.py)
    state.enemies = [target]
    state.owned[Weapon.SHOTGUN] = True
    state.weapon = Weapon.SHOTGUN
    pool = WEAPONS[Weapon.SHOTGUN].ammo_pool
    state.ammo[pool] = 1

    # Keep pellets on the centerline so this measures range independently of spread.
    with patch.object(state.rng, "uniform", return_value=0.0):
        fire(sounds, state)

    assert state.ammo[pool] == 0
    sounds["shotgun"].play.assert_called_once()
    assert target.hp == target.max_hp - (SHOTGUN_PELLETS if hits else 0)
    assert target.alive
    assert state.kills == 0


def test_nuke_kills_regular_enemies_but_spares_boss(sounds: SoundMocks, state: GameState) -> None:
    enemy, boss = Enemy(4.5, 5.5), Boss(6.5, 5.5)
    state.enemies = [enemy, boss]
    state.weapon = Weapon.NUKE
    fire(sounds, state)
    assert not enemy.alive
    assert boss.hp == boss.max_hp
    assert state.kills == 1
    sounds["enemy_die"].play.assert_called_once()
    sounds["boss_die"].play.assert_not_called()
