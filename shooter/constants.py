"""
Global constants, colors, and shared config for the game.
"""

import math
from dataclasses import dataclass
from enum import IntEnum

WIDTH, HEIGHT = 1024, 768
FOV = math.pi / 3
# Half the width of the flat view plane at depth 1. Screen columns are evenly spaced
# across it; equal angles between columns would bend straight walls.
HALF_VIEW_WIDTH = math.tan(FOV / 2)
NUM_RAYS = WIDTH
MAX_DEPTH = 20
FPS = 60
# Heights are in wall heights: the floor is at 0 and the ceiling at 1.
EYE_HEIGHT = 0.5  # camera height while standing

MINIMAP_SCALE = 6  # each tile = 6 px on minimap
MINIMAP_MARGIN = 16

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (200, 50, 50)
GREEN = (50, 200, 50)
BLUE = (70, 130, 200)
GRAY = (100, 100, 100)
DARK = (40, 40, 40)
YELLOW = (240, 220, 60)
CEIL = (60, 60, 80)
FLOOR = (80, 70, 60)

TEX_SIZE = 64  # must stay a power of two for the floor renderer
SAMPLE_RATE = 22050
MASTER_VOLUME = 0.20
EFFECTS_VOLUME = 0.20
MUSIC_VOLUME = 0.12

PLAYER_MAX_HP = 100
PLAYER_MOVE_SPEED = 0.003
PLAYER_ROT_SPEED = math.radians(240) / 1000  # arrow-key rotation in radians per ms
PLAYER_SPRINT_MULT = 1.8
PLAYER_MARGIN = 0.2
MOUSE_SENSITIVITY = 0.003

# Peaks near 0.4 wall heights after 300 ms: over barriers, under the ceiling.
JUMP_VELOCITY = 0.0027
GRAVITY = 0.000009
MAX_JUMP_HEIGHT = 0.42  # where the ceiling stops a jump that starts on a barrier


class Weapon(IntEnum):
    """Weapon ids, which index WEAPONS and the player's owned flags."""

    PISTOL = 0
    SHOTGUN = 1
    GATLING = 2
    ROCKETS = 3
    NUKE = 4


@dataclass(frozen=True)
class WeaponDefinition:
    name: str
    ammo_pool: int
    fire_interval_ms: int
    pickup_ammo: int
    color: tuple[int, int, int]  # pickup halo and minimap marker
    initially_owned: bool = False


# Indexed by Weapon. Pistol and gatling share ammo pool 0.
WEAPONS = (
    WeaponDefinition("Pistol", 0, 200, 15, (230, 200, 70), True),
    WeaponDefinition("Shotgun", 1, 600, 8, (220, 60, 40)),
    WeaponDefinition("Gatling", 0, 60, 100, (180, 180, 200)),
    WeaponDefinition("Rockets", 2, 800, 5, (255, 120, 40)),
    WeaponDefinition("Nuke", 3, 1200, 0, (200, 40, 40), True),
)
INITIAL_AMMO = (50, 0, 0, 1)
MAX_AMMO = (999, 50, 30, 1)
EMPTY_CLICK_DELAY = 200  # ms before another empty-click sound

DAMAGE_COOLDOWN_MS = 500
ENEMY_SPACING = 0.4  # tiles chasing enemies keep from those nearer the player
PICKUP_RADIUS = 0.6
PISTOL_DAMAGE = 2
SHOTGUN_PELLETS = 8
SHOTGUN_SPREAD = 0.1  # max pellet angle off the crosshair (radians)
SHOTGUN_RANGE = 6
GATLING_SPREAD = 0.08
ROCKET_SPEED = 0.008  # world units per ms
ROCKET_HIT_RADIUS = 0.6
ROCKET_BLAST_RADIUS = 3.0
ROCKET_MAX_HITS = 12  # damage at the epicenter
ROCKET_SELF_DAMAGE = 30  # max hp damage to player at the epicenter
EXPLOSION_DURATION = 320  # ms of explosion visual

FOOTSTEP_WALK_INTERVAL = 350  # ms between footstep sounds
FOOTSTEP_SPRINT_INTERVAL = 200
DOOR_OPEN_DURATION = 5000  # ms before a door auto-closes
DOOR_RETRY_DELAY = 500  # ms to retry closing an occupied door
DOOR_ANIM_DURATION = 400  # ms for a door to slide open or closed
LEVEL_BANNER_DURATION = 1200  # ms the "LEVEL N" banner stays up
SPAWN_GRACE_DURATION = 2000  # ms without enemy damage while the player gets oriented

SPAWN_REGULAR_COUNT = 7
SPAWN_SCOUT_COUNT = 5
SPAWN_SPIDER_COUNT = 4
SPAWN_HEALTH_PACK_COUNT = 6
SPAWN_WEAPON_PICKUP_COUNT = 8
SPAWN_ENEMY_MIN_DIST = 5  # manhattan distance from player start
SPAWN_PICKUP_MIN_DIST = 3
