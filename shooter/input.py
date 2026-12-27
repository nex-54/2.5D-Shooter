"""Pygame event handling, pause controls, and mouse capture."""

from __future__ import annotations

import pygame

from shooter.combat import fire_weapon
from shooter.constants import MAX_AMMO, MOUSE_SENSITIVITY, WEAPONS, Weapon
from shooter.simulation import open_door
from shooter.state import GameState, reset_game
from shooter.types import Sfx

# Scancodes, like movement, so the number row works on every keyboard layout.
_WEAPON_KEYS = {
    pygame.KSCAN_1: Weapon.PISTOL,
    pygame.KSCAN_2: Weapon.SHOTGUN,
    pygame.KSCAN_3: Weapon.GATLING,
    pygame.KSCAN_4: Weapon.ROCKETS,
    pygame.KSCAN_0: Weapon.NUKE,
}
_WEAPON_CYCLE_KEYS = {pygame.KSCAN_Z: -1, pygame.KSCAN_C: 1}
_CHEAT_BUFFER_SIZE = 5


def handle_events(state: GameState, sfx: Sfx, pressed_scancodes: set[int]) -> bool:
    """Process all pygame events. Returns False if the game should quit."""
    # event.get() drains a whole batch before the main loop can recapture the mouse.
    ignore_mouse_motion = state.paused
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return False
        elif event.type == pygame.KEYDOWN:
            pressed_scancodes.add(event.scancode)
            if event.key == pygame.K_ESCAPE:
                if state.game_over:
                    return False
                ignore_mouse_motion = True
                if state.paused:
                    state.paused = False
                else:
                    _pause(state, pressed_scancodes)
                continue
            if state.paused:
                if event.key == pygame.K_q:
                    return False
                continue
            if event.scancode == pygame.KSCAN_R and state.game_over:
                reset_game(state)
                pressed_scancodes.clear()
                continue
            if not state.game_over and state.hp > 0:
                _handle_cheat_key(state, event.key, sfx)
            if event.scancode in _WEAPON_KEYS and not state.game_over:
                new_weapon = _WEAPON_KEYS[event.scancode]
                if state.owned[new_weapon]:
                    state.switch_weapon(new_weapon)
            if event.scancode in _WEAPON_CYCLE_KEYS and not state.game_over:
                state.cycle_weapon(_WEAPON_CYCLE_KEYS[event.scancode])
            if event.scancode == pygame.KSCAN_X and not state.game_over:
                state.fire_key_held = True
                fire_weapon(state, sfx)
            if event.scancode == pygame.KSCAN_E and not state.game_over:
                open_door(state, sfx)
        elif event.type == pygame.KEYUP:
            pressed_scancodes.discard(event.scancode)
            if event.scancode == pygame.KSCAN_X:
                state.fire_key_held = False
        elif event.type == pygame.WINDOWFOCUSLOST:
            # Key/button releases may happen outside our window, even after death.
            pressed_scancodes.clear()
            state.release_fire()
            if not state.game_over:
                _pause(state, pressed_scancodes)
                ignore_mouse_motion = True
        elif event.type == pygame.MOUSEMOTION:
            if not state.game_over and not state.paused and not ignore_mouse_motion:
                state.pa += event.rel[0] * MOUSE_SENSITIVITY
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1 and state.paused:
                state.paused = False  # the click that resumes doesn't fire
            elif event.button == 1 and not state.game_over:
                state.mouse_held = True
                fire_weapon(state, sfx)
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                state.mouse_held = False
    return True


def _handle_cheat_key(state: GameState, key: int, sfx: Sfx) -> None:
    """Watch recent letter presses without swallowing normal gameplay controls."""
    # Pygame letter keycodes stay lowercase with Shift or Caps Lock held.
    if not pygame.K_a <= key <= pygame.K_z:
        return
    state.cheat_buffer = (state.cheat_buffer + chr(key))[-_CHEAT_BUFFER_SIZE:]
    if state.cheat_buffer == "iddqd":
        state.god_mode = not state.god_mode
    elif state.cheat_buffer == "idkfa":
        state.owned = [True] * len(WEAPONS)
        state.ammo = list(MAX_AMMO)
    else:
        return
    state.cheat_buffer = ""
    sfx["pickup"].play()


def _pause(state: GameState, pressed_scancodes: set[int]) -> None:
    """Freeze gameplay, dropping held input so nothing sticks on resume."""
    state.paused = True
    state.release_fire()
    state.cheat_buffer = ""
    pressed_scancodes.clear()


def capture_mouse(captured: bool) -> None:
    """Hide and grab the cursor for mouselook, or hand it back."""
    pygame.mouse.set_visible(not captured)
    pygame.event.set_grab(captured)
