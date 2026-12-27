"""Wandering and chasing enemies respect solid tiles while moving through clear space."""

import math
import random

import pytest

from shooter.combat import update_enemies
from shooter.entities import Boss, Enemy, Scout, Spider
from shooter.map import BARRIER_TILE, DOOR_TILE, EXIT_TILE, FLOOR_TILE, WALL_TILE, LevelState
from shooter.state import GameState
from shooter.types import Sfx


@pytest.mark.parametrize(
    "dx, dy",
    ((1, 1), (1, -1), (-1, 1), (-1, -1)),
    ids=("southeast", "northeast", "southwest", "northwest"),
)
@pytest.mark.parametrize(
    "tile", (WALL_TILE, DOOR_TILE, BARRIER_TILE, EXIT_TILE), ids=("wall", "door", "barrier", "exit")
)
def test_wandering_cannot_enter_solid_tile_corners(
    dx: int, dy: int, tile: int, world: LevelState
) -> None:
    # Every enemy kind wanders with Enemy._wander, and any step crosses the 0.001 gap.
    world.maze[10][10] = tile
    x = 9.999 if dx > 0 else 11.001
    y = 9.999 if dy > 0 else 11.001
    enemy = Enemy(x, y, random.Random(0))
    enemy.wander_angle = math.atan2(dy, dx)
    enemy.wander_timer = 1000

    enemy.update(world, 1.5, 1.5, 50)

    assert not world.is_obstacle(enemy.x, enemy.y)
    assert world.tile_at(enemy.x, enemy.y) != EXIT_TILE


@pytest.mark.parametrize(
    "enemy_type",
    (Enemy, Boss, Scout, Spider),
    ids=("enemy", "boss", "scout", "spider"),
)
def test_wandering_still_moves_through_clear_space(
    enemy_type: type[Enemy], world: LevelState
) -> None:
    enemy = enemy_type(10.5, 10.5, random.Random(0))
    enemy.wander_angle = math.pi / 4
    enemy.wander_timer = 1000

    enemy.update(world, 1.5, 1.5, 50)

    assert enemy.x > 10.5
    assert enemy.y > 10.5
    assert enemy.moving


@pytest.mark.parametrize(
    "dx, dy",
    ((1, 0), (-1, 0), (0, 1), (0, -1)),
    ids=("east", "west", "south", "north"),
)
@pytest.mark.parametrize(
    "enemy_type, tile",
    [
        pytest.param(enemy_type, tile, id=f"{enemy_type.__name__.lower()}-{name}")
        # Scouts and spiders chase with Enemy's code.
        for enemy_type in (Enemy, Boss)
        for tile, name in (
            (WALL_TILE, "wall"),
            (DOOR_TILE, "door"),
            (BARRIER_TILE, "barrier"),
            (EXIT_TILE, "exit"),
        )
        # Bosses only chase through sight lines. Only barriers let them see the player.
        if enemy_type is not Boss or tile == BARRIER_TILE
    ],
)
def test_chasing_enemies_cannot_cross_solid_tiles(
    dx: int, dy: int, enemy_type: type[Enemy], tile: int, world: LevelState
) -> None:
    # Block the entire route so a chasing enemy cannot detour around the tile.
    if dx:
        for row in world.maze[1:-1]:
            row[10] = WALL_TILE
    else:
        world.maze[10] = [WALL_TILE] * len(world.maze[10])
    world.maze[10][10] = tile
    x, y = 10.5 - dx * 0.501, 10.5 - dy * 0.501
    enemy = enemy_type(x, y, random.Random(0))
    enemy.alert = True

    enemy.update(world, x + dx * 4, y + dy * 4, 50)

    assert enemy.alert
    assert not enemy.attacking
    assert (enemy.x, enemy.y) == (x, y)
    assert not enemy.moving


@pytest.mark.parametrize(
    "enemy_type", (Enemy, Scout, Spider, Boss), ids=("enemy", "scout", "spider", "boss")
)
def test_chasing_enemies_advance_toward_a_visible_player(
    enemy_type: type[Enemy], world: LevelState
) -> None:
    enemy = enemy_type(10.5, 10.5, random.Random(0))

    enemy.update(world, 14.5, 14.5, 50)

    assert enemy.alert
    assert enemy.moving
    assert not enemy.attacking
    assert enemy.x > 10.5
    assert enemy.y > 10.5
    assert math.hypot(enemy.x - 10.5, enemy.y - 10.5) == pytest.approx(enemy.speed * 50)


@pytest.mark.parametrize(
    "tile", (WALL_TILE, DOOR_TILE, BARRIER_TILE, EXIT_TILE), ids=("wall", "door", "barrier", "exit")
)
def test_alert_enemies_detour_until_they_can_attack(tile: int, state: GameState, sfx: Sfx) -> None:
    state.world.maze[4][5] = tile
    state.px, state.py = 7.5, 4.5
    state.god_mode = True
    state.enemies = [Enemy(3.5, 4.5), Scout(2.5, 4.5), Spider(1.5, 4.5)]
    for enemy in state.enemies:
        enemy.alert = True

    for _ in range(120):
        positions = [(e.x, e.y) for e in state.enemies]
        update_enemies(state, 50, sfx)
        for enemy, (x, y) in zip(state.enemies, positions, strict=True):
            assert state.world.has_clear_path(x, y, enemy.x, enemy.y)
            assert math.hypot(enemy.x - x, enemy.y - y) <= enemy.speed * 50 + 1e-9
        if all(e.attacking for e in state.enemies):
            break

    assert all(e.attacking and not e.moving for e in state.enemies)


def test_chase_cannot_cut_through_diagonally_touching_walls(world: LevelState) -> None:
    world.maze[5][4] = world.maze[4][5] = WALL_TILE
    enemy = Enemy(4.999, 4.999)
    enemy.alert = True

    enemy.update(world, 7.5, 7.5, 50)

    assert enemy.moving
    assert enemy.x < 5 and enemy.y < 5


def test_door_changes_redirect_a_blocked_chase_next_frame(state: GameState, sfx: Sfx) -> None:
    for row in state.world.maze:
        row[5] = WALL_TILE
    state.world.maze[5][5] = DOOR_TILE
    state.px, state.py = 8.5, 4.5
    enemy = Enemy(4.999, 4.5)
    enemy.alert = True
    state.enemies = [enemy]

    update_enemies(state, 50, sfx)
    assert not enemy.moving
    # The wall ahead still blocks direct pursuit. The only route is through the door.
    state.world.maze[5][5] = FLOOR_TILE
    update_enemies(state, 50, sfx)
    assert enemy.moving and enemy.y > 4.5
    state.world.maze[5][5] = DOOR_TILE
    update_enemies(state, 50, sfx)
    assert not enemy.moving


def test_boss_keeps_wandering_until_the_player_is_visible(world: LevelState) -> None:
    boss = Boss(3.5, 4.5)
    boss.wander_angle = math.pi
    boss.wander_timer = 1000
    world.maze[4][5] = DOOR_TILE

    boss.update(world, 7.5, 4.5, 50)
    assert boss.alert and boss.x < 3.5

    world.maze[4][5] = FLOOR_TILE
    boss.update(world, 7.5, 4.5, 50)
    assert boss.x > 3.5
