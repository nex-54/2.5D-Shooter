"""Footsteps must follow the player's pace and only sound while walking on the ground."""

import pygame
import pytest

from shooter.constants import FOOTSTEP_SPRINT_INTERVAL, FOOTSTEP_WALK_INTERVAL, PLAYER_MARGIN
from shooter.map import WALL_TILE
from shooter.simulation import update_player
from shooter.sound import FOOTSTEP_SOUNDS
from shooter.state import GameState
from tests.support import Keys, SoundMocks


def walk(state: GameState, sounds: SoundMocks, duration: int, *keys: int) -> list[str]:
    """Hold W for some milliseconds and return the step sounds in the order they played."""
    heard: list[str] = []
    for name in FOOTSTEP_SOUNDS:
        sounds[name].play.side_effect = lambda name=name: heard.append(name)
    for _ in range(0, duration, 10):
        update_player(state, 10, Keys(*keys), {pygame.KSCAN_W}, sounds.sfx)
    return heard


@pytest.fixture
def state(state: GameState) -> GameState:
    state.px, state.py = 2.5, 5.5
    return state


@pytest.mark.parametrize(
    "keys, interval",
    (((), FOOTSTEP_WALK_INTERVAL), ((pygame.K_LSHIFT,), FOOTSTEP_SPRINT_INTERVAL)),
    ids=("walk", "sprint"),
)
def test_footsteps_alternate_at_the_players_pace(
    keys: tuple[int, ...], interval: int, state: GameState, sounds: SoundMocks
) -> None:
    # The first step sounds at once, then one follows after each interval.
    assert walk(state, sounds, 3 * interval + 50, *keys) == [*FOOTSTEP_SOUNDS, *FOOTSTEP_SOUNDS]


def test_footsteps_stop_in_the_air_and_against_a_wall(state: GameState, sounds: SoundMocks) -> None:
    assert walk(state, sounds, 500, pygame.K_SPACE) == []
    assert not state.on_ground

    state.px, state.jump_height, state.jump_vel = 5 - PLAYER_MARGIN - 1e-6, 0.0, 0.0
    state.world.maze[5][5] = WALL_TILE
    assert walk(state, sounds, 500) == []
    assert state.on_ground
